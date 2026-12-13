import hashlib
import secrets
from datetime import datetime, timedelta, timezone

from flask import Blueprint, request
from flask_login import current_user, login_required
from sqlalchemy import case, func, update
from sqlalchemy.exc import IntegrityError, OperationalError

from extensions import db, limiter
from models import Application, Interview, InterviewTurn, Job
from routes.common import error, interview_json, iso, success

bp = Blueprint("interviews", __name__, url_prefix="/api/interviews")
candidate_bp = Blueprint("candidate_interviews", __name__, url_prefix="/candidate-api/interviews")


def allocate_turn(interview_id, speaker, message, allowed_statuses, count_invitation_use=False):
    """Allocate and insert one turn atomically against the interview row."""
    try:
        result = db.session.execute(
            update(Interview).where(Interview.id == interview_id,
                                    Interview.status.in_(allowed_statuses)).values(
                turn_sequence=Interview.turn_sequence + 1,
                **({"invitation_use_count": Interview.invitation_use_count + 1,
                    "invitation_last_used_at": datetime.now(timezone.utc)} if count_invitation_use else {}),
            )
            .returning(Interview.turn_sequence)
        )
        sequence = result.scalar_one_or_none()
        if sequence is None:
            db.session.rollback()
            return None, "Interview is not accepting turns."
        turn = InterviewTurn(interview_id=interview_id, sequence_number=sequence,
                             speaker=speaker, message=message)
        db.session.add(turn)
        db.session.flush()
        db.session.commit()
        return turn, None
    except (IntegrityError, OperationalError):
        db.session.rollback()
        return None, "A concurrent interview update conflicted. Please retry."


def digest_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def recruiter_interview(interview_id):
    return Interview.query.join(Job).filter(
        Interview.id == interview_id, Job.recruiter_id == current_user.id
    ).first()


def invited_interview(interview_id):
    authorization = request.headers.get("Authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return Interview.query.filter_by(
        id=interview_id, invitation_token_hash=digest_token(token)
    ).first()


def check_invitation(interview):
    now = datetime.now(timezone.utc)
    expires = interview.invitation_expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if interview.invitation_revoked_at is not None:
        return "This invitation has been revoked.", 410
    if expires <= now:
        if interview.status in {"invited", "scheduled"}:
            interview.status = "expired"
            db.session.commit()
        return "This invitation has expired.", 410
    if interview.status in {"cancelled", "expired"}:
        return "This interview is not available.", 410
    return None


@bp.get("")
@login_required
def list_interviews():
    items = Interview.query.join(Job).filter(Job.recruiter_id == current_user.id).order_by(Interview.created_at.desc()).all()
    return success([interview_json(item, include_token_state=True) for item in items])


@bp.post("")
@login_required
def create_interview():
    data = request.get_json(silent=True) or {}
    application_id = data.get("application_id")
    application = Application.query.join(Job).filter(
        Application.id == application_id, Application.recruiter_id == current_user.id,
        Job.recruiter_id == current_user.id,
    ).first() if isinstance(application_id, int) else None
    if application is None:
        return error("Application not found.", 404)
    scheduled_at = None
    if data.get("scheduled_at"):
        try:
            scheduled_at = datetime.fromisoformat(data["scheduled_at"].replace("Z", "+00:00"))
            if scheduled_at.tzinfo is None:
                return error("scheduled_at must include a timezone.", 400)
        except (AttributeError, TypeError, ValueError):
            return error("scheduled_at must be an ISO 8601 timestamp.", 400)
    ttl = data.get("expires_in_hours", 168)
    if not isinstance(ttl, int) or isinstance(ttl, bool) or not 1 <= ttl <= 720:
        return error("expires_in_hours must be between 1 and 720.", 400)
    raw_token = secrets.token_urlsafe(32)
    interview = Interview(
        candidate_id=application.candidate_id, job_id=application.job_id,
        application_id=application.id, invitation_token_hash=digest_token(raw_token),
        invitation_expires_at=datetime.now(timezone.utc) + timedelta(hours=ttl),
        scheduled_at=scheduled_at, status="scheduled" if scheduled_at else "invited",
    )
    db.session.add(interview)
    db.session.commit()
    return success({**interview_json(interview, include_token_state=True),
                    "invitation_token": raw_token,
                    "invitation_path": f"/candidate/interviews/{interview.id}#token={raw_token}"}, 201)


@bp.get("/<int:interview_id>")
@login_required
def get_interview(interview_id):
    interview = recruiter_interview(interview_id)
    if interview is None:
        return error("Interview not found.", 404)
    turns = [{"sequence_number": turn.sequence_number, "speaker": turn.speaker,
              "message": turn.message, "timestamp": iso(turn.timestamp)} for turn in interview.turns]
    return success({**interview_json(interview, include_token_state=True), "turns": turns})


@bp.post("/<int:interview_id>/turns")
@login_required
def add_interviewer_turn(interview_id):
    interview = recruiter_interview(interview_id)
    if interview is None:
        return error("Interview not found.", 404)
    data = request.get_json(silent=True) or {}
    message = data.get("message")
    if not isinstance(message, str) or not message.strip() or len(message) > 12000:
        return error("message must contain 1 to 12000 characters.", 400)
    if interview.status not in {"invited", "scheduled", "in_progress"}:
        return error("Interview is not accepting turns.", 409)
    turn, issue = allocate_turn(interview.id, "interviewer", message.strip(),
                                {"invited", "scheduled", "in_progress"})
    if issue:
        return error(issue, 409)
    return success({"sequence_number": turn.sequence_number, "speaker": turn.speaker,
                    "message": turn.message, "timestamp": iso(turn.timestamp)}, 201)


@bp.post("/<int:interview_id>/revoke")
@login_required
def revoke_interview(interview_id):
    interview = recruiter_interview(interview_id)
    if interview is None:
        return error("Interview not found.", 404)
    if interview.status == "completed":
        return error("Completed interviews cannot be modified.", 409)
    now = datetime.now(timezone.utc)
    changed = db.session.execute(update(Interview).where(
        Interview.id == interview.id, Interview.status != "completed"
    ).values(invitation_revoked_at=now, status="cancelled")).rowcount
    if not changed:
        db.session.rollback()
        return error("Completed interviews cannot be modified.", 409)
    db.session.commit()
    return success(interview_json(interview, include_token_state=True))


@candidate_bp.before_request
def require_token_route_segment():
    # Candidate routes authenticate exclusively with the high-entropy invitation token.
    return None


@candidate_bp.get("/<int:interview_id>")
@limiter.limit("60 per minute")
def candidate_state(interview_id):
    interview = invited_interview(interview_id)
    if interview is None:
        return error("Invitation not found.", 404)
    issue = check_invitation(interview)
    if issue:
        return error(*issue)
    turns = [{"sequence_number": turn.sequence_number, "speaker": turn.speaker,
              "message": turn.message, "timestamp": iso(turn.timestamp)} for turn in interview.turns]
    return success({"id": interview.id, "status": interview.status,
                    "scheduled_at": iso(interview.scheduled_at), "started_at": iso(interview.started_at),
                    "completed_at": iso(interview.completed_at), "job": {"title": interview.job.title,
                    "description": interview.job.description, "interview_duration": interview.job.interview_duration},
                    "candidate_name": interview.candidate.name, "turns": turns})


@candidate_bp.post("/<int:interview_id>/start")
@limiter.limit("30 per minute")
def candidate_start(interview_id):
    interview = invited_interview(interview_id)
    if interview is None:
        return error("Invitation not found.", 404)
    issue = check_invitation(interview)
    if issue:
        return error(*issue)
    if interview.status == "completed":
        return error("Interview has already been completed.", 409)
    now = datetime.now(timezone.utc)
    if interview.scheduled_at is not None:
        scheduled_at = interview.scheduled_at
        if scheduled_at.tzinfo is None:
            scheduled_at = scheduled_at.replace(tzinfo=timezone.utc)
        if now < scheduled_at:
            return error("This interview cannot start before its scheduled time.", 409)
    changed = db.session.execute(update(Interview).where(
        Interview.id == interview.id, Interview.status.in_({"invited", "scheduled", "in_progress"})
    ).values(
        started_at=func.coalesce(Interview.started_at, now), status="in_progress",
        invitation_use_count=Interview.invitation_use_count + case((Interview.started_at.is_(None), 1), else_=0),
        invitation_last_used_at=case((Interview.started_at.is_(None), now), else_=Interview.invitation_last_used_at),
    )).rowcount
    if not changed:
        db.session.rollback()
        return error("Interview is no longer available.", 409)
    db.session.refresh(interview)
    db.session.commit()
    return success({"id": interview.id, "status": interview.status, "started_at": iso(interview.started_at)})


@candidate_bp.post("/<int:interview_id>/responses")
@limiter.limit("60 per minute")
def candidate_response(interview_id):
    interview = invited_interview(interview_id)
    if interview is None:
        return error("Invitation not found.", 404)
    issue = check_invitation(interview)
    if issue:
        return error(*issue)
    if interview.status != "in_progress":
        return error("Start the interview before submitting a response.", 409)
    data = request.get_json(silent=True) or {}
    message = data.get("message")
    if not isinstance(message, str) or not message.strip() or len(message) > 12000:
        return error("message must contain 1 to 12000 characters.", 400)
    turn, issue = allocate_turn(interview.id, "candidate", message.strip(), {"in_progress"},
                                count_invitation_use=True)
    if issue:
        return error(issue, 409)
    return success({"sequence_number": turn.sequence_number, "speaker": turn.speaker,
                    "timestamp": iso(turn.timestamp)}, 201)


@candidate_bp.post("/<int:interview_id>/complete")
@limiter.limit("20 per minute")
def candidate_complete(interview_id):
    interview = invited_interview(interview_id)
    if interview is None:
        return error("Invitation not found.", 404)
    issue = check_invitation(interview)
    if issue:
        return error(*issue)
    if interview.status != "in_progress":
        return error("Interview is not in progress.", 409)
    now = datetime.now(timezone.utc)
    changed = db.session.execute(update(Interview).where(
        Interview.id == interview.id, Interview.status == "in_progress"
    ).values(status="completed", completed_at=now,
             invitation_use_count=Interview.invitation_use_count + 1,
             invitation_last_used_at=now)).rowcount
    if not changed:
        db.session.rollback()
        return error("Interview is not in progress.", 409)
    interview.application.application_status = "interview"
    db.session.commit()
    db.session.refresh(interview)
    return success({"id": interview.id, "status": interview.status,
                    "completed_at": iso(interview.completed_at)})
