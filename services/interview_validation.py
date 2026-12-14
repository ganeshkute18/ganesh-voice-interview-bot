import re


class InterviewValidationError(ValueError):
    pass


_UNSAFE_PERSONAL_TOPIC = re.compile(
    r"\b(?:how old are you|what(?: is|'s) your (?:age|gender|race|ethnicity|religion|disability|nationality|citizenship|sexual orientation)|"
    r"are you (?:married|pregnant)|do you have children|how confident are you|describe your personality|"
    r"how honest are you|what is your medical history)\b",
    re.IGNORECASE,
)


def _neutral_text(value, field, maximum, minimum=1):
    value = _text(value, field, maximum, minimum)
    if _UNSAFE_PERSONAL_TOPIC.search(value):
        raise InterviewValidationError(f"{field} asks about a protected or irrelevant personal topic.")
    return value


def _text(value, field, maximum, minimum=1):
    if not isinstance(value, str):
        raise InterviewValidationError(f"{field} must be text.")
    value = value.strip()
    if not minimum <= len(value) <= maximum:
        raise InterviewValidationError(f"{field} has an invalid length.")
    return value


def validate_plan(raw, duration_minutes):
    if not isinstance(raw, dict):
        raise InterviewValidationError("The interview plan was malformed.")
    objective = _neutral_text(raw.get("objective"), "objective", 500)
    role_summary = _neutral_text(raw.get("role_summary"), "role_summary", 700)
    competencies = raw.get("competencies")
    if not isinstance(competencies, list) or not 1 <= len(competencies) <= 8:
        raise InterviewValidationError("The interview plan must contain one to eight competencies.")
    cleaned, seen, total_minutes = [], set(), 0
    categories = {"experience", "technical", "problem_solving", "collaboration", "communication", "role_specific"}
    for item in competencies:
        if not isinstance(item, dict):
            raise InterviewValidationError("A planned competency was malformed.")
        key = _text(item.get("id"), "competency id", 60)
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", key) or key in seen:
            raise InterviewValidationError("Competency identifiers must be unique lowercase identifiers.")
        seen.add(key)
        category = item.get("category")
        if category not in categories:
            raise InterviewValidationError("A planned question category was invalid.")
        minutes = item.get("minutes")
        if not isinstance(minutes, int) or isinstance(minutes, bool) or not 1 <= minutes <= duration_minutes:
            raise InterviewValidationError("A competency time allocation was invalid.")
        total_minutes += minutes
        areas = item.get("resume_areas", [])
        if not isinstance(areas, list) or len(areas) > 5:
            raise InterviewValidationError("Resume areas must be a short list.")
        cleaned.append({
            "id": key,
            "name": _neutral_text(item.get("name"), "competency name", 100),
            "description": _neutral_text(item.get("description"), "competency description", 450),
            "category": category,
            "minutes": minutes,
            "question_objective": _neutral_text(item.get("question_objective"), "question objective", 350),
            "resume_areas": [_neutral_text(area, "resume area", 240) for area in areas],
        })
    if total_minutes > duration_minutes:
        raise InterviewValidationError("Planned sections exceed the configured interview duration.")
    return {"objective": objective, "role_summary": role_summary, "competencies": cleaned,
            "allocated_minutes": total_minutes}


def validate_initial_question(raw, competency_ids):
    if not isinstance(raw, dict):
        raise InterviewValidationError("The generated question was malformed.")
    question = _neutral_text(raw.get("question"), "question", 650)
    if question.count("?") != 1 or "\n" in question:
        raise InterviewValidationError("The interviewer must ask exactly one clear question at a time.")
    competency_id = raw.get("competency_id")
    if competency_id not in competency_ids:
        raise InterviewValidationError("The question selected an unplanned competency.")
    objective = _neutral_text(raw.get("objective"), "question objective", 350)
    return {"question": question, "competency_id": competency_id, "objective": objective}


def validate_followup(raw, competency_ids):
    if not isinstance(raw, dict):
        raise InterviewValidationError("The generated next step was malformed.")
    action = raw.get("action")
    if action not in {"clarify", "deepen", "example", "contribution", "advance", "close"}:
        raise InterviewValidationError("The generated interview action was invalid.")
    if action == "close":
        return {"action": action, "closing_message": _text(raw.get("closing_message"), "closing message", 500)}
    question = _neutral_text(raw.get("question"), "question", 650)
    if question.count("?") != 1 or "\n" in question:
        raise InterviewValidationError("The interviewer must ask exactly one clear question at a time.")
    competency_id = raw.get("competency_id")
    if competency_id not in competency_ids:
        raise InterviewValidationError("The question selected an unplanned competency.")
    objective = _neutral_text(raw.get("objective"), "question objective", 350)
    return {"action": action, "question": question, "competency_id": competency_id, "objective": objective}
