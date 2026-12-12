from flask import Blueprint, request
from flask_login import current_user, login_required

from extensions import db
from models import Evaluation, Interview, Job
from routes.common import error, iso, success

bp = Blueprint("evaluations", __name__, url_prefix="/api/evaluations")


def owned_interview(interview_id):
    return Interview.query.join(Job).filter(
        Interview.id == interview_id, Job.recruiter_id == current_user.id
    ).first()


def evaluation_json(item):
    return {"id": item.id, "interview_id": item.interview_id,
            "criterion_scores": item.criterion_scores, "strengths": item.strengths,
            "improvement_areas": item.improvement_areas, "summary": item.summary,
            "created_at": iso(item.created_at)}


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
    db.session.add(evaluation)
    db.session.commit()
    return success(evaluation_json(evaluation))
