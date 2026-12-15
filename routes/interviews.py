import hashlib
import secrets
import uuid
import hashlib
from datetime import datetime, timedelta, timezone

from flask import Blueprint, current_app, request
from flask_login import current_user, login_required
from sqlalchemy import case, func, update
from sqlalchemy.exc import IntegrityError, OperationalError
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from extensions import db, limiter
from models import Application, Interview, InterviewTurn, Job
from routes.common import candidate_token_rate_key, error, interview_json, iso, success
from services.groq_client import InterviewAIError
from services.interview_engine import (
    InterviewConflict,
    InterviewStateError,
    complete_interview_early,
    generate_next_question,
    prepare_plan,
    start_interview,
)
from services.interview_validation import InterviewValidationError
from services.audio_validation import AudioValidationError
from services.voice_interview import question_audio, transcribe_candidate_audio

bp = Blueprint("interviews", __name__, url_prefix="/api/interviews")
candidate_bp = Blueprint("candidate_interviews", __name__, url_prefix="/candidate-api/interviews")


def allocate_turn(interview_id, speaker, message, allowed_statuses, count_invitation_use=False,
                  expected_sequence=None, client_turn_id=None, turn_metadata=None):
    """Allocate and insert one turn atomically against the interview row."""
    try:
        conditions = [Interview.id == interview_id, Interview.status.in_(allowed_statuses)]
        if expected_sequence is not None:
            conditions.append(Interview.turn_sequence == expected_sequence)
        result = db.session.execute(
            update(Interview).where(*conditions).values(
                turn_sequence=Interview.turn_sequence + 1,
                **({"invitation_use_count": Interview.invitation_use_count + 1,
                    "invitation_last_used_at": datetime.now(timezone.utc)} if count_invitation_use else {}),
            )
            .returning(Interview.turn_sequence)
        )
        sequence = result.scalar_one_or_none()
        if sequence is None:
            db.session.rollback()
            return None, "The interview changed while your response was being saved. Refresh and retry."
        turn = InterviewTurn(interview_id=interview_id, sequence_number=sequence,
                             speaker=speaker, message=message, client_turn_id=client_turn_id,
                             turn_metadata=turn_metadata)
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
              "message": turn.message, "timestamp": iso(turn.timestamp),
              "turn_metadata": turn.turn_metadata} for turn in interview.turns]
    return success({**interview_json(interview, include_token_state=True, include_ai_state=True), "turns": turns})


@bp.post("/<int:interview_id>/prepare")
@login_required
@limiter.limit("5 per minute")
def prepare_ai_interview(interview_id):
    interview = recruiter_interview(interview_id)
    if interview is None:
        return error("Interview not found.", 404)
    if not current_app.config.get("INTERVIEW_AI_ENABLED", True):
        return error("AI interviews are disabled.", 503)
    try:
        plan = prepare_plan(interview.id)
    except InterviewValidationError as exc:
        return error(str(exc), 400)
    except InterviewStateError as exc:
        return error(str(exc), 409)
    except InterviewConflict as exc:
        return error(str(exc), 409)
    except InterviewAIError as exc:
        return error(str(exc), 503)
    db.session.refresh(interview)
    return success({"interview_id": interview.id, "interview_plan": plan,
                    "current_stage": interview.current_stage})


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
    if interview.interview_plan:
        return error("AI interview questions are generated from the persisted plan and conversation.", 409)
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
    ai_enabled = current_app.config.get("INTERVIEW_AI_ENABLED", True)
    awaiting = bool(ai_enabled and interview.status == "in_progress" and interview.turns
                    and interview.turns[-1].speaker == "candidate")
    ai_provider = current_app.config.get("LLM_PROVIDER", "gemini")
    speech_provider = current_app.config.get("SPEECH_TO_TEXT_PROVIDER", "groq")
    speech_free_tier_ready = current_app.config.get("SPEECH_PROVIDER_BILLING_TIER", "unknown") == "free"
    return success({"id": interview.id, "status": interview.status,
                    "scheduled_at": iso(interview.scheduled_at), "started_at": iso(interview.started_at),
                    "completed_at": iso(interview.completed_at), "job": {"title": interview.job.title,
                    "description": interview.job.description, "interview_duration": interview.job.interview_duration},
                    "candidate_name": interview.candidate.name, "turns": turns,
                    "progress": interview.progress,
                    "covered_competencies": interview.covered_competencies or [],
                    "total_competencies": len((interview.interview_plan or {}).get("competencies", [])),
                    "total_question_count": interview.total_question_count,
                    "max_questions": current_app.config.get("INTERVIEW_MAX_QUESTIONS", 12),
                    "current_stage": interview.current_stage,
                    "awaiting_next_question": awaiting,
                    "privacy": {
                        "raw_audio_retained": False,
                        "text_answers_processed_by": ai_provider,
                        "voice_audio_processed_by": speech_provider if speech_free_tier_ready else "not enabled",
                    }})


@candidate_bp.get("/<int:interview_id>/voice-config")
@limiter.limit("30 per minute")
def candidate_voice_config(interview_id):
    interview = invited_interview(interview_id)
    if interview is None:
        return error("Invitation not found.", 404)
    issue = check_invitation(interview)
    if issue:
        return error(*issue)
    speech_free_tier_ready = current_app.config.get("SPEECH_PROVIDER_BILLING_TIER", "unknown") == "free"
    return success({
        "recording_enabled": bool(current_app.config.get("VOICE_RECORDING_ENABLED", True)) and speech_free_tier_ready,
        "speech_playback_enabled": bool(current_app.config.get("VOICE_PLAYBACK_ENABLED", True)) and speech_free_tier_ready,
        "supported_languages": current_app.config.get("VOICE_SUPPORTED_LANGUAGES", ["en"]),
        "default_language": current_app.config.get("VOICE_DEFAULT_LANGUAGE", "en"),
        "max_audio_bytes": current_app.config.get("VOICE_MAX_AUDIO_BYTES", 5 * 1024 * 1024),
        "max_audio_seconds": current_app.config.get("VOICE_MAX_AUDIO_SECONDS", 90),
        "supported_audio_types": ["audio/webm", "audio/ogg", "audio/wav", "audio/mpeg", "audio/mp4", "audio/flac"],
        "raw_audio_retained": False,
    })


@candidate_bp.post("/<int:interview_id>/transcription")
@limiter.limit("5 per minute")
@limiter.limit("20 per hour")
def candidate_transcription(interview_id):
    interview = invited_interview(interview_id)
    if interview is None:
        return error("Invitation not found.", 404)
    issue = check_invitation(interview)
    if issue:
        return error(*issue)
    if interview.status != "in_progress":
        return error("Start the interview before submitting a recording.", 409)
    if not current_app.config.get("VOICE_RECORDING_ENABLED", True):
        return error("Voice transcription is unavailable. You can type your response instead.", 503)
    if not interview.turns or interview.turns[-1].speaker != "interviewer":
        return error("Wait for the next interviewer question before recording a response.", 409)
    audio_file = request.files.get("audio")
    if audio_file is None:
        return error("An audio recording is required.", 400)
    try:
        audio_bytes = audio_file.stream.read(current_app.config.get("VOICE_MAX_AUDIO_BYTES", 5 * 1024 * 1024) + 1)
        language = request.form.get("language") or current_app.config.get("VOICE_DEFAULT_LANGUAGE", "en")
        transcription = transcribe_candidate_audio(interview.id, audio_bytes, audio_file.mimetype, language)
        receipt_payload = {
            "interview_id": interview.id,
            "transcript_hash": hashlib.sha256(transcription["transcript"].encode("utf-8")).hexdigest(),
            "metadata": transcription["metadata"],
        }
        serializer = URLSafeTimedSerializer(current_app.secret_key, salt="candidate-voice-transcript")
        return success({
            "transcript": transcription["transcript"],
            "language": transcription["language"],
            "duration_seconds": transcription["duration_seconds"],
            "voice_receipt": serializer.dumps(receipt_payload),
        })
    except AudioValidationError as exc:
        return error(str(exc), 400)
    except ValueError as exc:
        return error(str(exc), 400)
    except InterviewAIError as exc:
        return error(str(exc), 503)
    finally:
        # Explicitly close Werkzeug's request-scoped stream even on validation/provider errors.
        audio_file.close()


@candidate_bp.post("/<int:interview_id>/questions/<int:sequence_number>/audio")
@limiter.limit("5 per minute")
@limiter.limit("30 per hour")
def candidate_question_audio(interview_id, sequence_number):
    interview = invited_interview(interview_id)
    if interview is None:
        return error("Invitation not found.", 404)
    issue = check_invitation(interview)
    if issue:
        return error(*issue)
    if not current_app.config.get("VOICE_PLAYBACK_ENABLED", True):
        return error("Speech playback is unavailable. You can read the question instead.", 503)
    try:
        audio, mimetype, _metadata = question_audio(interview.id, sequence_number)
    except ValueError as exc:
        return error(str(exc), 404)
    except InterviewAIError as exc:
        return error(str(exc), 503)
    response = current_app.response_class(audio, mimetype=mimetype)
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@candidate_bp.post("/<int:interview_id>/start")
@limiter.limit("5 per minute")
@limiter.shared_limit("40 per day", scope="candidate-ai-generation", key_func=candidate_token_rate_key)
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
    if current_app.config.get("INTERVIEW_AI_ENABLED", True):
        try:
            start_interview(interview.id)
        except InterviewValidationError as exc:
            return error(str(exc), 400)
        except InterviewStateError as exc:
            return error(str(exc), 409)
        except InterviewConflict as exc:
            return error(str(exc), 409)
        except InterviewAIError as exc:
            return error(str(exc), 503)
        db.session.refresh(interview)
        return success({"id": interview.id, "status": interview.status, "started_at": iso(interview.started_at),
                        "total_question_count": interview.total_question_count})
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
@limiter.limit("10 per minute")
@limiter.shared_limit("40 per day", scope="candidate-ai-generation", key_func=candidate_token_rate_key)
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
    maximum_response = current_app.config.get("INTERVIEW_MAX_RESPONSE_LENGTH", 12000)
    if not isinstance(message, str) or not message.strip() or len(message) > maximum_response:
        return error(f"message must contain 1 to {maximum_response} characters.", 400)
    client_turn_id = None
    turn_metadata = {"source": "text"}
    if current_app.config.get("INTERVIEW_AI_ENABLED", True):
        raw_client_id = data.get("client_turn_id")
        try:
            client_turn_id = str(uuid.UUID(raw_client_id))
        except (ValueError, TypeError, AttributeError):
            return error("client_turn_id must be a valid UUID for AI interviews.", 400)
        existing = InterviewTurn.query.filter_by(interview_id=interview.id, client_turn_id=client_turn_id).first()
        if existing:
            if existing.speaker != "candidate" or existing.message != message.strip():
                return error("client_turn_id was already used for a different response.", 409)
            return success({"sequence_number": existing.sequence_number, "idempotent": True,
                            "next_question_pending": bool(interview.turns and interview.turns[-1].speaker == "candidate")})
        receipt = data.get("voice_receipt")
        if isinstance(receipt, str) and receipt:
            serializer = URLSafeTimedSerializer(current_app.secret_key, salt="candidate-voice-transcript")
            try:
                proof = serializer.loads(receipt, max_age=current_app.config.get("VOICE_RECEIPT_TTL_SECONDS", 300))
                expected_hash = hashlib.sha256(message.strip().encode("utf-8")).hexdigest()
                if proof.get("interview_id") == interview.id and proof.get("transcript_hash") == expected_hash:
                    provider = proof.get("metadata", {})
                    turn_metadata = {"source": "voice", "speech_provider": provider.get("provider"), "speech_model": provider.get("model")}
            except SignatureExpired:
                # Expired provenance does not invalidate a candidate's response.
                turn_metadata = {"source": "text"}
            except (BadSignature, AttributeError):
                return error("The voice transcript could not be verified. Please transcribe it again or type your response.", 400)
        if not interview.turns or interview.turns[-1].speaker != "interviewer":
            return error("Wait for the next interviewer question before submitting a response.", 409)
    turn, issue = allocate_turn(interview.id, "candidate", message.strip(), {"in_progress"},
                                count_invitation_use=True,
                                expected_sequence=interview.turn_sequence if client_turn_id else None,
                                client_turn_id=client_turn_id, turn_metadata=turn_metadata)
    if issue:
        return error(issue, 409)
    data = {"sequence_number": turn.sequence_number, "speaker": turn.speaker,
            "timestamp": iso(turn.timestamp), "next_question_pending": False}
    if client_turn_id:
        try:
            generate_next_question(interview.id)
        except (InterviewAIError, InterviewValidationError, InterviewConflict, InterviewStateError):
            data["next_question_pending"] = True
        else:
            data["next_question_pending"] = False
    return success(data, 201)


@candidate_bp.post("/<int:interview_id>/next-question")
@limiter.limit("10 per minute")
@limiter.shared_limit("40 per day", scope="candidate-ai-generation", key_func=candidate_token_rate_key)
def candidate_next_question(interview_id):
    interview = invited_interview(interview_id)
    if interview is None:
        return error("Invitation not found.", 404)
    issue = check_invitation(interview)
    if issue:
        return error(*issue)
    if not current_app.config.get("INTERVIEW_AI_ENABLED", True):
        return error("AI interviews are disabled.", 503)
    try:
        result = generate_next_question(interview.id)
    except InterviewValidationError as exc:
        return error(str(exc), 422)
    except InterviewAIError as exc:
        return error(str(exc), 503)
    except InterviewConflict as exc:
        return error(str(exc), 409)
    except InterviewStateError as exc:
        latest = interview.turns[-1] if interview.turns else None
        if interview.status == "in_progress" and latest and latest.speaker == "interviewer":
            return success({"already_generated": True, "sequence_number": latest.sequence_number})
        return error(str(exc), 409)
    return success(result)


@candidate_bp.post("/<int:interview_id>/complete")
@limiter.limit("5 per minute")
@limiter.shared_limit("40 per day", scope="candidate-ai-generation", key_func=candidate_token_rate_key)
def candidate_complete(interview_id):
    interview = invited_interview(interview_id)
    if interview is None:
        return error("Invitation not found.", 404)
    issue = check_invitation(interview)
    if issue:
        return error(*issue)
    if interview.status != "in_progress":
        return error("Interview is not in progress.", 409)
    if current_app.config.get("INTERVIEW_AI_ENABLED", True):
        try:
            completed = complete_interview_early(interview.id)
        except InterviewValidationError as exc:
            return error(str(exc), 422)
        except InterviewAIError as exc:
            return error(str(exc), 503)
        except InterviewConflict as exc:
            return error(str(exc), 409)
        except InterviewStateError as exc:
            return error(str(exc), 409)
        return success(completed)
    now = datetime.now(timezone.utc)
    changed = db.session.execute(update(Interview).where(
        Interview.id == interview.id, Interview.status == "in_progress"
    ).values(status="completed", current_stage="completed", completed_at=now,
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
