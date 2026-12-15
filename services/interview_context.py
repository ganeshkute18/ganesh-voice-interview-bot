import json
import re
from copy import deepcopy

from flask import current_app, has_app_context


def _limit(name, default):
    return current_app.config.get(name, default) if has_app_context() else default


def _sanitized_professional_text(content, candidate_name, maximum):
    sensitive_line = re.compile(
        r"^\s*(?:date of birth|dob|birth date|age|gender(?: identity)?|pronouns|race|ethnicity|religion|"
        r"disability|marital status|nationality|citizenship|country of origin|sexual orientation|medical history|"
        r"passport|home address|street address|health information|photo)\s*[:\-]",
        re.IGNORECASE,
    )
    lines = [line for line in content.splitlines() if not sensitive_line.search(line)]
    content = "\n".join(lines)
    if candidate_name:
        content = re.sub(re.escape(candidate_name), "[candidate]", content, flags=re.IGNORECASE)
    content = re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[email]", content, flags=re.IGNORECASE)
    content = re.sub(r"https?://\S+|www\.\S+", "[link]", content, flags=re.IGNORECASE)
    content = re.sub(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)", "[phone]", content)
    content = re.sub(r"\b\d{1,6}\s+[\w.' -]{2,40}\s(?:street|st\.?|avenue|ave\.?|road|rd\.?|drive|dr\.?|lane|ln\.?)\b[^\n]*", "[address]", content, flags=re.IGNORECASE)
    return content[:maximum]


def build_context(interview, include_turns=True):
    """Build bounded role/candidate context without sending direct identifiers."""
    candidate = interview.candidate
    job = interview.job
    plan = deepcopy(interview.interview_plan)
    if plan and isinstance(plan.get("competencies"), list):
        for competency in plan["competencies"]:
            competency["description"] = competency.get("description", "")[:300]
            competency["question_objective"] = competency.get("question_objective", "")[:200]
            competency["resume_areas"] = [area[:120] for area in competency.get("resume_areas", [])[:2]]
    context = {
        "job": {
            "title": job.title,
            "department": job.department,
            "description": (job.description or "")[:6000],
            "required_skills": (job.required_skills or [])[:30],
            "preferred_skills": (job.preferred_skills or [])[:20],
            "experience_required": job.experience_required,
            "interview_duration_minutes": job.interview_duration,
        },
        "candidate_professional_context": {
            "experience": _sanitized_professional_text(candidate.experience or "", candidate.name, 500),
            "skills": (candidate.skills or [])[:30],
            "resume_excerpt": _sanitized_professional_text(candidate.resume_text or "", candidate.name, 7000),
        },
        "interview_plan": plan,
        "progress": {
            "stage": interview.current_stage,
            "current_competency": interview.current_competency,
            "current_objective": interview.current_objective,
            "covered_competencies": interview.covered_competencies or [],
            "primary_question_count": interview.primary_question_count,
            "current_followup_count": interview.current_followup_count,
            "total_question_count": interview.total_question_count,
        },
        "conversation": [],
    }
    if include_turns:
        context["conversation"] = [
            {"speaker": turn.speaker, "message": turn.message[:1200]}
            for turn in (interview.turns or [])[-16:]
        ]
    maximum = max(12000, int(_limit("INTERVIEW_CONTEXT_MAX_CHARS", 24000)))
    while len(json.dumps(context, ensure_ascii=False)) > maximum and context["conversation"]:
        context["conversation"].pop(0)
    candidate_context = context["candidate_professional_context"]
    while len(json.dumps(context, ensure_ascii=False)) > maximum and candidate_context["skills"]:
        candidate_context["skills"].pop()
    for field in ("resume_excerpt",):
        while len(json.dumps(context, ensure_ascii=False)) > maximum and len(candidate_context[field]) > 500:
            candidate_context[field] = candidate_context[field][:len(candidate_context[field]) // 2]
    while len(json.dumps(context, ensure_ascii=False)) > maximum and len(context["job"]["description"]) > 500:
        context["job"]["description"] = context["job"]["description"][:len(context["job"]["description"]) // 2]
    return context
