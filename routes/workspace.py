import csv
import io
from datetime import datetime, timedelta, timezone

from flask import Blueprint, Response, request
from flask_login import current_user, login_required
from sqlalchemy import func

from extensions import db
from models import Application, Candidate, Evaluation, Interview, Job
from routes.common import error, iso, success

bp = Blueprint("workspace", __name__, url_prefix="/api")


def owned_job(job_id):
    return Job.query.filter_by(id=job_id, recruiter_id=current_user.id).first()


def csv_safe(value):
    """Prevent spreadsheet applications from interpreting exported untrusted text as formulas."""
    text = "" if value is None else str(value)
    stripped = text.lstrip(" \t\r\n")
    if stripped.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        return "'" + text
    if stripped and ord(stripped[0]) < 32:
        return "'" + text
    return text


@bp.get("/dashboard")
@login_required
def dashboard():
    recruiter_id = current_user.id
    active_jobs = Job.query.filter_by(recruiter_id=recruiter_id, status="active").count()
    total_jobs = Job.query.filter_by(recruiter_id=recruiter_id).count()
    candidates = Candidate.query.filter_by(recruiter_id=recruiter_id).count()
    total_interviews = Interview.query.join(Job).filter(Job.recruiter_id == recruiter_id).count()
    completed = Interview.query.join(Job).filter(
        Job.recruiter_id == recruiter_id, Interview.status == "completed"
    ).count()
    awaiting_review = Interview.query.join(Job).join(
        Application, Application.id == Interview.application_id
    ).outerjoin(Evaluation, Evaluation.interview_id == Interview.id).filter(
        Job.recruiter_id == recruiter_id,
        Interview.status == "completed",
        Evaluation.id.is_(None),
    ).count()
    upcoming = Interview.query.join(Job).filter(
        Job.recruiter_id == recruiter_id,
        Interview.status.in_(("invited", "scheduled")),
        Interview.scheduled_at.is_not(None),
        Interview.scheduled_at >= datetime.now(timezone.utc),
    ).count()

    pipeline_rows = db.session.query(
        Application.application_status, func.count(Application.id)
    ).join(Job).filter(Job.recruiter_id == recruiter_id).group_by(
        Application.application_status
    ).all()
    pipeline = {status: 0 for status in ("new", "reviewing", "interview", "shortlisted", "rejected", "hired")}
    pipeline.update({status: count for status, count in pipeline_rows})

    recent_candidates = Candidate.query.filter_by(recruiter_id=recruiter_id).order_by(
        Candidate.created_at.desc()
    ).limit(5).all()
    recent_interviews = Interview.query.join(Job).filter(
        Job.recruiter_id == recruiter_id
    ).order_by(Interview.created_at.desc()).limit(5).all()
    activity = []
    for candidate in recent_candidates:
        activity.append({"type": "candidate", "id": candidate.id, "title": candidate.name,
                         "status": "added", "created_at": iso(candidate.created_at)})
    for interview in recent_interviews:
        candidate = db.session.get(Candidate, interview.candidate_id)
        activity.append({"type": "interview", "id": interview.id,
                         "title": candidate.name if candidate else f"Candidate {interview.candidate_id}",
                         "status": interview.status, "created_at": iso(interview.created_at)})
    activity.sort(key=lambda item: item["created_at"] or "", reverse=True)

    return success({
        "metrics": {
            "active_jobs": active_jobs,
            "total_jobs": total_jobs,
            "candidates": candidates,
            "total_interviews": total_interviews,
            "completed_interviews": completed,
            "awaiting_review": awaiting_review,
            "upcoming_scheduled_interviews": upcoming,
        },
        "pipeline": pipeline,
        "recent_activity": activity[:8],
    })


@bp.get("/reports/workspace.csv")
@login_required
def workspace_report_csv():
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["Candidate", "Email", "Job", "Application status", "Interview status", "Interview date"])
    applications = Application.query.join(Job).join(Candidate).filter(
        Job.recruiter_id == current_user.id,
        Candidate.recruiter_id == current_user.id,
    ).all()
    for application in applications:
        interview = Interview.query.filter_by(application_id=application.id).order_by(
            Interview.created_at.desc()
        ).first()
        writer.writerow([
            csv_safe(application.candidate.name),
            csv_safe(application.candidate.email or ""),
            csv_safe(application.job.title),
            csv_safe(application.application_status),
            csv_safe(interview.status if interview else ""),
            csv_safe(iso(interview.completed_at or interview.started_at or interview.created_at) if interview else ""),
        ])
    return Response(output.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="northstar-workspace-report.csv"'})


@bp.post("/comparisons")
@login_required
def compare_candidates():
    data = request.get_json(silent=True) or {}
    job_id = data.get("job_id")
    candidate_ids = data.get("candidate_ids")
    if not isinstance(job_id, int):
        return error("job_id must be an integer.", 400)
    if not isinstance(candidate_ids, list) or not 2 <= len(candidate_ids) <= 3:
        return error("candidate_ids must contain 2 to 3 candidates.", 400)
    if any(not isinstance(candidate_id, int) for candidate_id in candidate_ids):
        return error("candidate_ids must contain integers.", 400)
    if len(set(candidate_ids)) != len(candidate_ids):
        return error("candidate_ids must be unique.", 400)
    job = owned_job(job_id)
    if job is None:
        return error("Job not found.", 404)
    candidates = Candidate.query.filter(
        Candidate.recruiter_id == current_user.id,
        Candidate.id.in_(candidate_ids),
    ).all()
    if len(candidates) != len(candidate_ids):
        return error("One or more candidates are not owned by this recruiter.", 404)
    comparison = []
    for candidate in candidates:
        application = Application.query.filter_by(
            candidate_id=candidate.id, job_id=job.id, recruiter_id=current_user.id
        ).first()
        if application is None:
            return error("All candidates must apply to the selected job.", 400)
        interview = Interview.query.filter_by(application_id=application.id).order_by(
            Interview.created_at.desc()
        ).first()
        evaluation = interview.evaluation if interview else None
        comparison.append({
            "candidate": {
                "id": candidate.id, "name": candidate.name, "email": candidate.email,
                "experience": candidate.experience, "education": candidate.education,
                "skills": candidate.skills, "recruiter_notes": candidate.recruiter_notes or "",
            },
            "application_status": application.application_status,
            "interview": None if interview is None else {
                "id": interview.id, "status": interview.status,
                "started_at": iso(interview.started_at), "completed_at": iso(interview.completed_at),
                "progress": interview.progress,
            },
            "evaluation": None if evaluation is None else {
                "criterion_scores": evaluation.criterion_scores,
                "strengths": evaluation.strengths,
                "improvement_areas": evaluation.improvement_areas,
                "summary": evaluation.summary,
                "ai_draft": bool(evaluation.ai_draft),
                "created_at": iso(evaluation.created_at),
                "missing_evidence": evaluation.ai_draft and not bool(evaluation.criterion_scores),
            },
        })
    return success({"job": {"id": job.id, "title": job.title},
                    "candidates": comparison})


@bp.get("/reports/interviews/<int:interview_id>/csv")
@login_required
def interview_report_csv(interview_id):
    interview = Interview.query.join(Job).filter(
        Interview.id == interview_id, Job.recruiter_id == current_user.id
    ).first()
    if interview is None:
        return error("Interview not found.", 404)
    candidate = db.session.get(Candidate, interview.candidate_id)
    evaluation = interview.evaluation
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["Interview Report"])
    writer.writerow(["Job", csv_safe(interview.job.title)])
    writer.writerow(["Candidate", csv_safe(candidate.name)])
    writer.writerow(["Candidate email", csv_safe(candidate.email or "")])
    writer.writerow(["Interview status", csv_safe(interview.status)])
    writer.writerow(["Interview date", csv_safe(iso(interview.completed_at or interview.started_at or interview.created_at))])
    writer.writerow(["Recruiter notes", csv_safe(candidate.recruiter_notes or "")])
    writer.writerow([])
    writer.writerow(["Question", "Candidate answer"])
    last_question = ""
    for turn in interview.turns:
        if turn.speaker == "interviewer":
            last_question = turn.message
        elif turn.speaker == "candidate":
            writer.writerow([csv_safe(last_question), csv_safe(turn.message)])
    writer.writerow([])
    writer.writerow(["Evaluation criterion", "Evidence/status", "Strengths", "Areas to explore", "Summary"])
    if evaluation:
        writer.writerow(["", "", csv_safe("; ".join(evaluation.strengths)), csv_safe("; ".join(evaluation.improvement_areas)), csv_safe(evaluation.summary)])
        for criterion, value in evaluation.criterion_scores.items():
            writer.writerow([csv_safe(criterion), csv_safe(str(value)), "", "", ""])
    return Response(output.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="interview-{interview.id}-report.csv"'})
