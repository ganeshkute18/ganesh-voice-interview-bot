from flask import Blueprint, current_app, request
from flask_login import current_user, login_required

from extensions import db
from extensions import limiter
from models import Evaluation, Interview, Job
from routes.common import error, iso, success
from services.evaluation_service import EvaluationValidationError, generate_evaluation_draft
from services.groq_client import InterviewAIError

bp = Blueprint("evaluations", __name__, url_prefix="/api/evaluations")


def owned_interview(interview_id):
    return Interview.query.join(Job).filter(
        Interview.id == interview_id, Job.recruiter_id == current_user.id
    ).first()


def evaluation_json(item):
    return {"id": item.id, "interview_id": item.interview_id,
            "criterion_scores": item.criterion_scores, "strengths": item.strengths,
            "improvement_areas": item.improvement_areas, "summary": item.summary,
            "created_at": iso(item.created_at), "ai_draft": bool(item.ai_draft)}


@bp.get("")
@login_required
def list_evaluations():
    items = Evaluation.query.join(Interview).join(Job).filter(Job.recruiter_id == current_user.id).all()
    return success([evaluation_json(item) for item in items])


@bp.get("/<int:interview_id>")
@login_required
def get_evaluation(interview_id):
    interview = owned_interview(interview_id)
    if interview is None:
        return error("Interview not found.", 404)
    if interview.evaluation is None:
        return error("Evaluation not found.", 404)
    return success(evaluation_json(interview.evaluation))


@bp.put("/<int:interview_id>")
@login_required
def save_evaluation(interview_id):
    interview = owned_interview(interview_id)
    if interview is None:
        return error("Interview not found.", 404)
    data = request.get_json(silent=True) or {}
    scores = data.get("criterion_scores", {})
    strengths = data.get("strengths", [])
    improvements = data.get("improvement_areas", [])
    summary = data.get("summary", "")
    if not isinstance(scores, dict) or not all(isinstance(k, str) and isinstance(v, (dict, int, float, str)) for k, v in scores.items()):
        return error("criterion_scores must be an object.", 400)
    if any(not isinstance(items, list) or any(not isinstance(item, str) for item in items)
           for items in (strengths, improvements)):
        return error("strengths and improvement_areas must be lists of strings.", 400)
    if not isinstance(summary, str) or len(summary) > 12000:
        return error("summary must be at most 12000 characters.", 400)
    evaluation = interview.evaluation or Evaluation(interview_id=interview.id)
    evaluation.criterion_scores = scores
    evaluation.strengths = strengths
    evaluation.improvement_areas = improvements
    evaluation.summary = summary
    evaluation.ai_draft = False
    db.session.add(evaluation)
    db.session.commit()
    return success(evaluation_json(evaluation))


@bp.post("/<int:interview_id>/generate")
@login_required
@limiter.limit("5 per hour")
def generate_evaluation(interview_id):
    interview = owned_interview(interview_id)
    if interview is None:
        return error("Interview not found.", 404)
    if not current_app.config.get("INTERVIEW_AI_ENABLED", True):
        return error("AI interviews are disabled.", 503)
    try:
        draft, metadata = generate_evaluation_draft(interview)
    except EvaluationValidationError as exc:
        return error(str(exc), 409)
    except InterviewAIError as exc:
        return error(str(exc), 503)
    ai_metadata = dict(interview.ai_metadata or {})
    usage = dict(ai_metadata.get("provider_usage") or {})
    call_usage = metadata.get("provider_usage") or {metadata.get("provider", "unknown"): {
        "requests": int(metadata.get("attempts", 1)),
        "input_tokens": metadata.get("input_tokens"), "output_tokens": metadata.get("output_tokens")}}
    for provider, counts in call_usage.items():
        provider_usage = dict(usage.get(provider) or {"requests": 0, "input_tokens": 0, "output_tokens": 0})
        provider_usage["requests"] = int(provider_usage.get("requests", 0)) + int(counts.get("requests", 0))
        for token_key in ("input_tokens", "output_tokens"):
            token_count = counts.get(token_key)
            if isinstance(token_count, int) and token_count >= 0:
                provider_usage[token_key] = int(provider_usage.get(token_key, 0)) + token_count
        usage[provider] = provider_usage
    ai_metadata["provider_usage"] = usage
    ai_metadata["last_generation"] = metadata
    ai_metadata["generation_count"] = int(ai_metadata.get("generation_count", 0)) + 1
    interview.ai_metadata = ai_metadata
    evaluation = interview.evaluation or Evaluation(interview_id=interview.id)
    evaluation.criterion_scores = draft["criterion_scores"]
    evaluation.strengths = draft["strengths"]
    evaluation.improvement_areas = draft["improvement_areas"]
    evaluation.summary = draft["summary"]
    evaluation.ai_draft = True
    db.session.add(evaluation)
    db.session.commit()
    return success(evaluation_json(evaluation))
