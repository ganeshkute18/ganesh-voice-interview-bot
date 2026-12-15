from flask import current_app

from services.groq_client import InterviewAIError, generate_json
from services.llm_client import claim_generation_budget
from services.interview_context import _sanitized_professional_text
from services.evaluation_prompts import EVALUATION_SYSTEM_PROMPT


class EvaluationValidationError(ValueError):
    pass


def _string_list(value, field, max_items=8, maximum=500):
    if not isinstance(value, list) or len(value) > max_items:
        raise EvaluationValidationError(f"{field} is invalid.")
    cleaned = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item.strip()) > maximum:
            raise EvaluationValidationError(f"{field} is invalid.")
        cleaned.append(item.strip())
    return cleaned


def generate_evaluation_draft(interview):
    if interview.status != "completed":
        raise EvaluationValidationError("Only completed interviews can be evaluated.")
    turns = interview.turns or []
    answers = [turn.message for turn in turns if turn.speaker == "candidate"]
    if not answers:
        raise EvaluationValidationError("The interview has no candidate answers to evaluate.")
    candidate_answers = [
        _sanitized_professional_text(answer, interview.candidate.name, 3000)
        for answer in answers[-12:]
    ]
    plan_competencies = (interview.interview_plan or {}).get("competencies") or []
    if plan_competencies:
        competencies = [{"name": item["name"], "description": item["description"][:300]}
                        for item in plan_competencies[:8]]
    else:
        skills = (interview.job.required_skills or []) + (interview.job.preferred_skills or [])
        competencies = [{"name": str(skill)[:100], "description": "Assess only relevant evidence from the interview."}
                        for skill in list(dict.fromkeys(skills))[:8]]
    if not competencies:
        competencies = [{"name": "Role-specific experience", "description": "Evidence relevant to the role."}]
    context = {
        "job": {"title": interview.job.title[:160],
                "description": _sanitized_professional_text(interview.job.description or "", None, 2500),
                "required_skills": (interview.job.required_skills or [])[:20],
                "preferred_skills": (interview.job.preferred_skills or [])[:20]},
        "predefined_competencies": competencies,
        "candidate_answers_in_order": candidate_answers,
    }
    for attempt in range(2):
        if attempt:
            context["validation_note"] = "The prior assessment failed evidence/schema validation. Correct the JSON. Use only predefined competencies and exact excerpts copied from candidate answers; never invent evidence."
        claim_generation_budget(interview.id)
        raw, metadata = generate_json(
            EVALUATION_SYSTEM_PROMPT,
            context,
            max_tokens=min(1800, int(current_app.config.get("LLM_MAX_OUTPUT_TOKENS", 2200))),
        )
        try:
            result = validate_evaluation(raw, competencies, candidate_answers)
            return result, metadata
        except EvaluationValidationError as exc:
            if attempt:
                raise InterviewAIError("The AI evaluator returned an invalid evidence draft.", "invalid_structured_output") from exc
    raise InterviewAIError("The AI evaluator returned an invalid evidence draft.", "invalid_structured_output")


def validate_evaluation(raw, competencies, candidate_answers):
    if not isinstance(raw, dict) or not isinstance(raw.get("competencies"), list):
        raise EvaluationValidationError("The AI evaluator returned a malformed assessment.")
    names = {item["name"] for item in competencies}
    if len(raw["competencies"]) != len(names):
        raise EvaluationValidationError("The AI evaluator changed the competency list.")
    answers_joined = "\n".join(candidate_answers)
    checked = {}
    for item in raw["competencies"]:
        if not isinstance(item, dict) or item.get("name") not in names or item["name"] in checked:
            raise EvaluationValidationError("The AI evaluator returned an unknown competency.")
        score = item.get("score")
        if score is not None and (not isinstance(score, int) or isinstance(score, bool) or not 1 <= score <= 5):
            raise EvaluationValidationError("The AI evaluator returned an invalid rubric score.")
        sufficiency = item.get("evidence_sufficiency")
        if sufficiency not in {"none", "limited", "sufficient"}:
            raise EvaluationValidationError("The AI evaluator returned invalid evidence sufficiency.")
        evidence = _string_list(item.get("evidence"), "evidence", max_items=4, maximum=500)
        if any(quote not in answers_joined for quote in evidence):
            raise EvaluationValidationError("The AI evaluator cited evidence that is not present in candidate answers.")
        if score is not None and not evidence:
            raise EvaluationValidationError("A rubric score requires direct answer evidence.")
        if sufficiency == "none" and (evidence or score is not None):
            raise EvaluationValidationError("Insufficient evidence cannot have quotes or a score.")
        checked[item["name"]] = {
            "score": score,
            "evidence_sufficiency": sufficiency,
            "evidence": evidence,
            "strengths": _string_list(item.get("strengths"), "competency strengths", maximum=300),
            "areas_to_explore": _string_list(item.get("areas_to_explore"), "areas_to_explore", maximum=300),
        }
    summary = raw.get("summary")
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 3000:
        raise EvaluationValidationError("The AI evaluator returned an invalid summary.")
    return {
        "criterion_scores": checked,
        "strengths": _string_list(raw.get("strengths"), "strengths", maximum=500),
        "improvement_areas": _string_list(raw.get("improvement_areas"), "improvement_areas", maximum=500),
        "summary": summary.strip(),
    }
