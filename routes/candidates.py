import io
import re

from flask import Blueprint, current_app, request, send_file
from flask_login import current_user, login_required
from sqlalchemy import and_, func, or_

from extensions import db
from models import Application, Candidate, Job
from resume_parser import extract_resume_text, validate_resume_content
from routes.common import candidate_json, error, success
from werkzeug.utils import secure_filename

bp = Blueprint("candidates", __name__, url_prefix="/api/candidates")
ALLOWED_EXTENSIONS = {"pdf", "docx"}
TEXT_FIELDS = {"name": 160, "phone": 40, "experience": 120}
TEXT_FIELDS["recruiter_notes"] = 5000


def owned_candidate(candidate_id):
    return Candidate.query.filter_by(id=candidate_id, recruiter_id=current_user.id).first()


def normalize_email(value):
    if value is None or value == "":
        return None
    if not isinstance(value, str) or len(value) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value.strip()):
        raise ValueError("email must be a valid email address.")
    return value.strip().lower()


def duplicate_candidate(values, exclude_id=None):
    query = Candidate.query.filter_by(recruiter_id=current_user.id)
    if values.get("email"):
        email_query = query.filter(Candidate.email == values["email"])
        if exclude_id is not None:
            email_query = email_query.filter(Candidate.id != exclude_id)
        match = email_query.first()
        if match:
            return match
    if values.get("phone") and values.get("name"):
        query = query.filter(func.lower(Candidate.name) == values["name"].lower(),
                             Candidate.phone == values["phone"])
    else:
        return None
    if exclude_id is not None:
        query = query.filter(Candidate.id != exclude_id)
    return query.first()


def validate_candidate(data, partial=False):
    if not isinstance(data, dict):
        return None, "A JSON object is required."
    values = {}
    for field, limit in TEXT_FIELDS.items():
        if field not in data and partial:
            continue
        value = data.get(field)
        if field == "name" and (not isinstance(value, str) or not value.strip()):
            return None, "name is required."
        if value is not None and (not isinstance(value, str) or len(value) > limit):
            return None, f"{field} is invalid."
        values[field] = value.strip() if isinstance(value, str) else value
    if "email" in data or not partial:
        try:
            values["email"] = normalize_email(data.get("email"))
        except ValueError as exc:
            return None, str(exc)
    for field in ("skills", "education"):
        if field in data or not partial:
            value = data.get(field, [])
            if not isinstance(value, list) or any(not isinstance(item, str) or len(item) > 300 for item in value):
                return None, f"{field} must be a list of strings."
            values[field] = [item.strip() for item in value if item.strip()]
    return values, None


@bp.get("")
@login_required
def list_candidates():
    query = Candidate.query.filter_by(recruiter_id=current_user.id)
    search = request.args.get("q", "").strip()
    raw_job_id = request.args.get("job_id")
    if raw_job_id and not raw_job_id.isdigit():
        return error("job_id must be an integer.", 400)
    job_id = int(raw_job_id) if raw_job_id else None
    status = request.args.get("status")
    if status and status not in {"new", "reviewing", "interview", "shortlisted", "rejected", "hired"}:
        return error("status is invalid.", 400)
    if search:
        pattern = f"%{search}%"
        query = query.filter(or_(Candidate.name.ilike(pattern), Candidate.email.ilike(pattern), Candidate.skills.cast(db.String).ilike(pattern)))
    application_filters = []
    if job_id:
        application_filters.append(Application.job_id == job_id)
    if status:
        application_filters.append(Application.application_status == status)
    if application_filters:
        query = query.filter(Candidate.applications.any(and_(*application_filters)))
    candidates = query.order_by(Candidate.created_at.desc()).distinct().all()
    return success([candidate_json(candidate) for candidate in candidates])


@bp.post("")
@login_required
def create_candidate():
    values, issue = validate_candidate(request.get_json(silent=True))
    if issue:
        return error(issue, 400)
    if duplicate_candidate(values):
        return error("The candidate could not be created with those details.", 409)
    candidate = Candidate(recruiter_id=current_user.id, **values)
    db.session.add(candidate)
    db.session.commit()
    return success(candidate_json(candidate), 201)


@bp.post("/upload")
@login_required
def upload_candidate_resume():
    file = request.files.get("file")
    if file is None or not file.filename:
        return error("file is required.", 400)
    safe_name = secure_filename(file.filename)
    extension = safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if extension not in ALLOWED_EXTENSIONS:
        return error("Only PDF and DOCX resumes are supported.", 400)
    info, issue = validate_candidate({
        "name": request.form.get("name"), "email": request.form.get("email") or None,
        "phone": request.form.get("phone"), "experience": request.form.get("experience"),
        "education": [], "skills": [],
    })
    if issue:
        return error(issue, 400)
    if duplicate_candidate(info):
        return error("The candidate could not be created with those details.", 409)
    content = file.read()
    if not content:
        return error("The uploaded resume is empty.", 400)
    try:
        validate_resume_content(content, safe_name)
        resume_text = extract_resume_text(content, safe_name)
    except Exception:
        return error("The uploaded resume could not be parsed.", 400)
    try:
        storage_key = current_app.extensions["private_storage"].save(safe_name, content)
        candidate = Candidate(recruiter_id=current_user.id, resume_text=resume_text,
                              resume_storage_key=storage_key, **info)
        db.session.add(candidate)
        db.session.flush()
        job_id = request.form.get("job_id", type=int)
        if job_id:
            job = Job.query.filter_by(id=job_id, recruiter_id=current_user.id).first()
            if job is None:
                raise LookupError("Job not found.")
            db.session.add(Application(candidate_id=candidate.id, job_id=job.id,
                                       recruiter_id=current_user.id, application_status="new"))
        db.session.commit()
        current_app.logger.info("security_event=resume_upload recruiter_id=%s candidate_id=%s request_id=%s", current_user.id, candidate.id, request.environ.get("REQUEST_ID", "-"))
    except LookupError as exc:
        db.session.rollback()
        if "storage_key" in locals():
            current_app.extensions["private_storage"].delete(storage_key)
        return error(str(exc), 404)
    except Exception:
        db.session.rollback()
        if "storage_key" in locals():
            current_app.extensions["private_storage"].delete(storage_key)
        return error("The candidate could not be saved.", 500)
    return success(candidate_json(candidate, include_resume=True), 201)


@bp.get("/<int:candidate_id>")
@login_required
def get_candidate(candidate_id):
    candidate = owned_candidate(candidate_id)
    return error("Candidate not found.", 404) if candidate is None else success(candidate_json(candidate, include_resume=True))


@bp.patch("/<int:candidate_id>")
@login_required
def update_candidate(candidate_id):
    candidate = owned_candidate(candidate_id)
    if candidate is None:
        return error("Candidate not found.", 404)
    values, issue = validate_candidate(request.get_json(silent=True), partial=True)
    if issue:
        return error(issue, 400)
    duplicate_values = {**values, "name": values.get("name", candidate.name)}
    if duplicate_candidate(duplicate_values, exclude_id=candidate.id):
        return error("The candidate could not be updated with those details.", 409)
    for key, value in values.items():
        setattr(candidate, key, value)
    db.session.commit()
    return success(candidate_json(candidate, include_resume=True))


@bp.post("/<int:candidate_id>/applications")
@login_required
def associate_candidate(candidate_id):
    candidate = owned_candidate(candidate_id)
    if candidate is None:
        return error("Candidate not found.", 404)
    data = request.get_json(silent=True) or {}
    job_id = data.get("job_id")
    status = data.get("application_status", "new")
    job = Job.query.filter_by(id=job_id, recruiter_id=current_user.id).first() if isinstance(job_id, int) else None
    if job is None:
        return error("Job not found.", 404)
    if status not in {"new", "reviewing", "interview", "shortlisted", "rejected", "hired"}:
        return error("application_status is invalid.", 400)
    existing = Application.query.filter_by(candidate_id=candidate.id, job_id=job.id).first()
    if existing:
        return error("Candidate is already associated with this job.", 409)
    application = Application(candidate_id=candidate.id, job_id=job.id,
                              recruiter_id=current_user.id, application_status=status)
    db.session.add(application)
    db.session.commit()
    return success({"id": application.id, "candidate_id": candidate.id,
                    "job_id": job.id, "application_status": status}, 201)


@bp.get("/<int:candidate_id>/resume")
@login_required
def download_resume(candidate_id):
    candidate = owned_candidate(candidate_id)
    if candidate is None or not candidate.resume_storage_key:
        current_app.logger.warning("security_event=resume_access_denied recruiter_id=%s candidate_id=%s request_id=%s", current_user.id, candidate_id, request.environ.get("REQUEST_ID", "-"))
        return error("Resume not found.", 404)
    try:
        data = current_app.extensions["private_storage"].read(candidate.resume_storage_key)
    except FileNotFoundError:
        return error("Resume not found.", 404)
    current_app.logger.info("security_event=resume_download recruiter_id=%s candidate_id=%s request_id=%s", current_user.id, candidate_id, request.environ.get("REQUEST_ID", "-"))
    return send_file(io.BytesIO(data), mimetype="application/octet-stream",
                     as_attachment=True, download_name=f"candidate-{candidate.id}-resume")
