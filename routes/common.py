import hashlib

from flask import jsonify, request
from flask_limiter.util import get_remote_address


def error(message, status):
    return jsonify({"ok": False, "error": {"message": message}}), status


def candidate_token_rate_key():
    """Rate-limit candidate AI requests by a non-reversible invitation token digest."""
    authorization = request.headers.get("Authorization", "")
    token = authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""
    return "candidate:" + hashlib.sha256(token.encode("utf-8")).hexdigest() if token else get_remote_address()


def success(data, status=200):
    return jsonify({"ok": True, "data": data}), status


def iso(value):
    return value.isoformat() if value else None


def job_json(job):
    return {
        "id": job.id, "recruiter_id": job.recruiter_id, "title": job.title,
        "department": job.department, "description": job.description,
        "required_skills": job.required_skills, "preferred_skills": job.preferred_skills,
        "experience_required": job.experience_required, "interview_duration": job.interview_duration,
        "status": job.status, "created_at": iso(job.created_at),
    }


def candidate_json(candidate, include_resume=False):
    result = {
        "id": candidate.id, "name": candidate.name, "email": candidate.email,
        "phone": candidate.phone, "experience": candidate.experience,
        "education": candidate.education, "skills": candidate.skills,
        "recruiter_notes": candidate.recruiter_notes or "",
        "created_at": iso(candidate.created_at),
        "applications": [{"id": a.id, "job_id": a.job_id, "application_status": a.application_status}
                         for a in candidate.applications],
    }
    if include_resume:
        result["resume_text"] = candidate.resume_text
    return result


def interview_json(interview, include_token_state=False, include_ai_state=False):
    result = {
        "id": interview.id, "candidate_id": interview.candidate_id, "job_id": interview.job_id,
        "application_id": interview.application_id, "status": interview.status,
        "scheduled_at": iso(interview.scheduled_at), "started_at": iso(interview.started_at),
        "completed_at": iso(interview.completed_at), "created_at": iso(interview.created_at),
        "invitation_expires_at": iso(interview.invitation_expires_at),
    }
    if include_token_state:
        result.update({"invitation_revoked": bool(interview.invitation_revoked_at),
                       "invitation_use_count": interview.invitation_use_count})
    if include_ai_state:
        result.update({
            "interview_plan": interview.interview_plan,
            "current_stage": interview.current_stage,
            "current_competency": interview.current_competency,
            "current_objective": interview.current_objective,
            "primary_question_count": interview.primary_question_count,
            "current_followup_count": interview.current_followup_count,
            "total_question_count": interview.total_question_count,
            "covered_competencies": interview.covered_competencies or [],
            "progress": interview.progress,
            "ai_metadata": interview.ai_metadata or {},
        })
    return result
