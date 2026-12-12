from flask import Blueprint, request
from flask_login import current_user, login_required
from extensions import db
from models import Job
from routes.common import error, job_json, success

bp = Blueprint("jobs", __name__, url_prefix="/api/jobs")
ALLOWED_STATUSES = {"draft", "active", "closed"}


def owned_job(job_id):
    return Job.query.filter_by(id=job_id, recruiter_id=current_user.id).first()


def validate_job(data, partial=False):
    if not isinstance(data, dict):
        return None, "A JSON object is required."
    values = {}
    fields = {
        "title": (str, 180), "department": (str, 120), "description": (str, 20000),
        "experience_required": (str, 120),
    }
    for field, (kind, limit) in fields.items():
        if field not in data and partial:
            continue
        value = data.get(field)
        if value is None and field in {"department", "experience_required"}:
            values[field] = None
        elif not isinstance(value, kind) or (field in {"title", "description"} and not value.strip()) or len(value) > limit:
            return None, f"{field} is invalid."
        else:
            values[field] = value.strip()
    for field in ("required_skills", "preferred_skills"):
        if field in data or not partial:
            value = data.get(field, [])
            if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() or len(item) > 100 for item in value):
                return None, f"{field} must be a list of non-empty strings."
            values[field] = [item.strip() for item in value]
    if "interview_duration" in data or not partial:
        duration = data.get("interview_duration", 30)
        if not isinstance(duration, int) or isinstance(duration, bool) or not 5 <= duration <= 180:
            return None, "interview_duration must be between 5 and 180 minutes."
        values["interview_duration"] = duration
    if "status" in data:
        if data["status"] not in ALLOWED_STATUSES:
            return None, "status is invalid."
        values["status"] = data["status"]
    return values, None


@bp.get("")
@login_required
def list_jobs():
    jobs = Job.query.filter_by(recruiter_id=current_user.id).order_by(Job.created_at.desc()).all()
    return success([job_json(job) for job in jobs])


@bp.post("")
@login_required
def create_job():
    values, issue = validate_job(request.get_json(silent=True))
    if issue:
        return error(issue, 400)
    job = Job(recruiter_id=current_user.id, **values)
    db.session.add(job)
    db.session.commit()
    return success(job_json(job), 201)


@bp.get("/<int:job_id>")
@login_required
def get_job(job_id):
    job = owned_job(job_id)
    return error("Job not found.", 404) if job is None else success(job_json(job))


@bp.patch("/<int:job_id>")
@login_required
def update_job(job_id):
    job = owned_job(job_id)
    if job is None:
        return error("Job not found.", 404)
    values, issue = validate_job(request.get_json(silent=True), partial=True)
    if issue:
        return error(issue, 400)
    for key, value in values.items():
        setattr(job, key, value)
    db.session.commit()
    return success(job_json(job))


@bp.delete("/<int:job_id>")
@login_required
def delete_job(job_id):
    job = owned_job(job_id)
    if job is None:
        return error("Job not found.", 404)
    db.session.delete(job)
    db.session.commit()
    return success({"deleted": True})


@bp.post("/<int:job_id>/activate")
@login_required
def activate_job(job_id):
    job = owned_job(job_id)
    if job is None:
        return error("Job not found.", 404)
    job.status = "active"
    db.session.commit()
    return success(job_json(job))


@bp.post("/<int:job_id>/close")
@login_required
def close_job(job_id):
    job = owned_job(job_id)
    if job is None:
        return error("Job not found.", 404)
    job.status = "closed"
    db.session.commit()
    return success(job_json(job))
