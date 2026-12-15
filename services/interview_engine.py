import re
from datetime import datetime, timezone
from difflib import SequenceMatcher

from flask import current_app
from sqlalchemy import case, func, select, update
from sqlalchemy.exc import IntegrityError, OperationalError

from extensions import db
from models import Interview, InterviewTurn
from services.groq_client import InterviewAIError, generate_json
from services.llm_client import claim_generation_budget
from services.interview_context import build_context
from services.interview_planner import create_plan
from services.interview_prompts import INITIAL_QUESTION_PROMPT, NEXT_QUESTION_PROMPT
from services.interview_validation import (
    InterviewValidationError,
    validate_followup,
    validate_initial_question,
)


class InterviewStateError(RuntimeError):
    pass


class InterviewConflict(RuntimeError):
    pass


def _config(name, default):
    return current_app.config.get(name, default)


def _plan_context(interview, plan=None):
    context = build_context(interview)
    if plan is not None:
        context["interview_plan"] = plan
    return context


def _record_generation(metadata, provider_meta):
    """Keep provider and token counters without retaining prompts or candidate content."""
    if not provider_meta:
        return
    metadata["last_generation"] = provider_meta
    metadata["generation_count"] = int(metadata.get("generation_count", 0)) + 1
    usage = dict(metadata.get("provider_usage") or {})
    call_usage = provider_meta.get("provider_usage") or {
        provider_meta.get("provider", "unknown"): {
            "requests": int(provider_meta.get("attempts", 1)),
            "input_tokens": provider_meta.get("input_tokens"),
            "output_tokens": provider_meta.get("output_tokens"),
        }
    }
    for provider, counts in call_usage.items():
        item = dict(usage.get(provider) or {"requests": 0, "input_tokens": 0, "output_tokens": 0})
        item["requests"] = int(item.get("requests", 0)) + int(counts.get("requests", 0))
        for key in ("input_tokens", "output_tokens"):
            count = counts.get(key)
            if isinstance(count, int) and count >= 0:
                item[key] = int(item.get(key, 0)) + count
        usage[provider] = item
    metadata["provider_usage"] = usage


def prepare_plan(interview_id):
    interview = db.session.get(Interview, interview_id)
    if interview is None:
        raise InterviewStateError("Interview not found.")
    if interview.interview_plan:
        return interview.interview_plan
    if interview.status not in {"invited", "scheduled"} or interview.started_at is not None:
        raise InterviewStateError("An interview plan cannot be replaced after the interview has started.")
    plan, provider_meta = create_plan(interview)
    metadata = dict(interview.ai_metadata or {})
    metadata["plan_generation"] = provider_meta
    _record_generation(metadata, provider_meta)
    result = db.session.execute(update(Interview).where(
        Interview.id == interview.id,
        Interview.status.in_({"invited", "scheduled"}),
        Interview.started_at.is_(None),
        Interview.interview_plan.is_(None),
    ).values(interview_plan=plan, current_stage="planned", ai_metadata=metadata))
    if result.rowcount != 1:
        db.session.rollback()
        current = db.session.get(Interview, interview_id)
        if current is not None and current.interview_plan:
            return current.interview_plan
        raise InterviewConflict("The interview changed while its plan was being prepared. Please retry.")
    db.session.commit()
    return plan


def _generate_initial(interview, plan):
    context = _plan_context(interview, plan)
    competencies = plan["competencies"]
    for retry in range(2):
        if retry:
            context["validation_note"] = "The prior JSON did not satisfy the schema. Return one valid question for a competency in the plan."
        claim_generation_budget(interview.id)
        raw, metadata = generate_json(INITIAL_QUESTION_PROMPT, context, max_tokens=500)
        try:
            result = validate_initial_question(raw, {item["id"] for item in competencies})
            if _is_duplicate(result["question"], interview.turns):
                raise InterviewValidationError("The opening question repeats an existing interviewer turn.")
            return result, metadata
        except InterviewValidationError:
            if retry:
                raise InterviewAIError("The AI interviewer could not prepare a valid opening question.")
    raise InterviewAIError("The AI interviewer could not prepare a valid opening question.")


def start_interview(interview_id):
    interview = db.session.get(Interview, interview_id)
    if interview is None:
        raise InterviewStateError("Interview not found.")
    if interview.status == "in_progress":
        return {"already_started": True}
    if interview.status not in {"invited", "scheduled"}:
        raise InterviewStateError("This interview cannot be started.")
    expected_sequence = interview.turn_sequence
    plan = interview.interview_plan
    plan_meta = None
    if not plan:
        plan, plan_meta = create_plan(interview)
    opening, question_meta = _generate_initial(interview, plan)
    now = datetime.now(timezone.utc)
    metadata = dict(interview.ai_metadata or {})
    if plan_meta:
        metadata["plan_generation"] = plan_meta
        _record_generation(metadata, plan_meta)
    _record_generation(metadata, question_meta)
    try:
        result = db.session.execute(update(Interview).where(
            Interview.id == interview.id,
            Interview.status.in_({"invited", "scheduled"}),
            Interview.started_at.is_(None),
            Interview.turn_sequence == expected_sequence,
        ).values(
            interview_plan=plan,
            status="in_progress",
            current_stage="active",
            started_at=func.coalesce(Interview.started_at, now),
            turn_sequence=Interview.turn_sequence + 1,
            primary_question_count=1,
            total_question_count=1,
            current_followup_count=0,
            current_competency=opening["competency_id"],
            current_objective=opening["objective"],
            progress=0.0,
            invitation_use_count=Interview.invitation_use_count + case((Interview.started_at.is_(None), 1), else_=0),
            invitation_last_used_at=case((Interview.started_at.is_(None), now), else_=Interview.invitation_last_used_at),
            ai_metadata=metadata,
        ).returning(Interview.turn_sequence))
        sequence = result.scalar_one_or_none()
        if sequence is None:
            db.session.rollback()
            existing = db.session.get(Interview, interview_id)
            if existing is not None and existing.status == "in_progress":
                return {"already_started": True}
            raise InterviewConflict("Another request changed this interview. Please refresh and retry.")
        db.session.add(InterviewTurn(
            interview_id=interview.id,
            sequence_number=sequence,
            speaker="interviewer",
            message=opening["question"],
            turn_metadata={"kind": "primary_question", "competency_id": opening["competency_id"],
                           "objective": opening["objective"], "provider": question_meta},
        ))
        db.session.commit()
        return {"already_started": False}
    except (IntegrityError, OperationalError) as exc:
        db.session.rollback()
        raise InterviewConflict("Another request changed this interview. Please refresh and retry.") from exc


def _normalized_question(value):
    return re.sub(r"[^a-z0-9 ]", "", value.lower()).split()


def _is_duplicate(question, turns):
    normalized = " ".join(_normalized_question(question))
    for turn in turns:
        if turn.speaker != "interviewer":
            continue
        previous = " ".join(_normalized_question(turn.message))
        if normalized == previous or SequenceMatcher(None, normalized, previous).ratio() >= 0.9:
            return True
        left, right = set(normalized.split()), set(previous.split())
        if left and right and len(left & right) / len(left | right) >= 0.88:
            return True
    return False


def _closing_message(context, metadata, interview_id):
    closing_context = {**context, "closing_required": True}
    claim_generation_budget(interview_id)
    raw, provider_meta = generate_json(
        NEXT_QUESTION_PROMPT + "\nThe interview has reached its configured limit. Return action close and a concise respectful closing_message; do not ask another question.",
        closing_context,
        max_tokens=350,
    )
    checked = validate_followup(raw, set())
    if checked["action"] != "close":
        raise InterviewValidationError("The AI interviewer did not return a closing message.")
    _record_generation(metadata, provider_meta)
    return checked["closing_message"]


def complete_interview_early(interview_id):
    interview = db.session.get(Interview, interview_id)
    if interview is None:
        raise InterviewStateError("Interview not found.")
    if interview.status != "in_progress" or not interview.interview_plan:
        raise InterviewStateError("This interview cannot be completed in its current state.")
    metadata = dict(interview.ai_metadata or {})
    message = _closing_message(_plan_context(interview), metadata, interview.id)
    now = datetime.now(timezone.utc)
    try:
        result = db.session.execute(update(Interview).where(
            Interview.id == interview.id,
            Interview.status == "in_progress",
            Interview.turn_sequence == interview.turn_sequence,
        ).values(
            turn_sequence=Interview.turn_sequence + 1,
            status="completed",
            current_stage="completed",
            completed_at=now,
            ai_metadata=metadata,
            invitation_use_count=Interview.invitation_use_count + 1,
            invitation_last_used_at=now,
        ).returning(Interview.turn_sequence))
        sequence = result.scalar_one_or_none()
        if sequence is None:
            db.session.rollback()
            raise InterviewConflict("The interview changed while completion was being prepared. Please refresh.")
        db.session.add(InterviewTurn(
            interview_id=interview.id,
            sequence_number=sequence,
            speaker="interviewer",
            message=message,
            turn_metadata={"kind": "closing", "competency_id": interview.current_competency,
                           "objective": "Close the interview politely.",
                           "provider": metadata.get("last_generation")},
        ))
        interview.application.application_status = "interview"
        db.session.commit()
        return {"id": interview.id, "status": "completed", "completed_at": now.isoformat(),
                "sequence_number": sequence}
    except (IntegrityError, OperationalError) as exc:
        db.session.rollback()
        raise InterviewConflict("The interview changed while completion was being prepared. Please retry.") from exc


def generate_next_question(interview_id):
    interview = db.session.get(Interview, interview_id)
    if interview is None:
        raise InterviewStateError("Interview not found.")
    if interview.status != "in_progress" or not interview.interview_plan:
        raise InterviewStateError("This interview is not ready for an AI question.")
    if not interview.turns or interview.turns[-1].speaker != "candidate":
        raise InterviewStateError("A candidate response is required before generating the next question.")
    expected_sequence = interview.turn_sequence

    context = _plan_context(interview)
    plan = interview.interview_plan
    all_ids = {item["id"] for item in plan["competencies"]}
    covered = list(interview.covered_competencies or [])
    current = interview.current_competency
    followups_allowed = _config("INTERVIEW_MAX_FOLLOWUPS_PER_QUESTION", 2)
    maximum_questions = _config("INTERVIEW_MAX_QUESTIONS", 12)
    duration = min(interview.job.interview_duration or 30, _config("INTERVIEW_MAX_DURATION_MINUTES", 180))
    started_at = interview.started_at
    if started_at and started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)
    elapsed = (datetime.now(timezone.utc) - started_at).total_seconds() / 60 if started_at else 0
    closing_required = interview.total_question_count >= maximum_questions or elapsed >= duration
    remaining = [item["id"] for item in plan["competencies"] if item["id"] not in covered and item["id"] != current]
    context["remaining_competencies"] = remaining
    context["generation_constraints"] = {
        "max_followups_per_primary_question": followups_allowed,
        "followups_already_used": interview.current_followup_count,
        "question_limit_reached": closing_required,
        "duration_limit_reached": elapsed >= duration,
        "must_advance_or_close": interview.current_followup_count >= followups_allowed,
    }

    result = None
    metadata = dict(interview.ai_metadata or {})
    provider_meta = None
    for retry in range(2):
        if retry:
            context["validation_note"] = "The previous output was invalid or repeated a question. Produce a different, valid next step using the allowed competency IDs."
        claim_generation_budget(interview.id)
        raw, provider_meta = generate_json(NEXT_QUESTION_PROMPT, context, max_tokens=600)
        current_sequence = db.session.execute(
            select(Interview.turn_sequence).where(Interview.id == interview_id)
        ).scalar_one_or_none()
        if current_sequence != expected_sequence:
            db.session.rollback()
            raise InterviewConflict("Another request already advanced this interview. Please refresh.")
        try:
            result = validate_followup(raw, all_ids)
            if result["action"] == "close":
                closing_required = True
                break
            if closing_required:
                raise InterviewValidationError("The configured limit requires a closing message.")
            if result["action"] in {"clarify", "deepen", "example", "contribution"}:
                if result["competency_id"] != current:
                    raise InterviewValidationError("A follow-up must stay on the current competency.")
                if interview.current_followup_count >= followups_allowed:
                    raise InterviewValidationError("The follow-up limit has been reached.")
            elif result["action"] == "advance":
                if result["competency_id"] not in remaining:
                    if not remaining:
                        closing_required = True
                        break
                    raise InterviewValidationError("The next competency must be uncovered and in the plan.")
            if result.get("question") and _is_duplicate(result["question"], interview.turns):
                raise InterviewValidationError("A repeated interviewer question was generated.")
            break
        except InterviewValidationError:
            if retry:
                raise InterviewAIError("The AI interviewer returned an invalid next step. Please retry.")
            result = None
    if provider_meta:
        _record_generation(metadata, provider_meta)

    new_covered = list(covered)
    new_stage = "active"
    new_current = current
    new_objective = interview.current_objective
    new_followup_count = interview.current_followup_count
    primary_count = interview.primary_question_count
    total_count = interview.total_question_count
    new_progress = interview.progress

    if closing_required or (result and result["action"] == "close"):
        message = result["closing_message"] if result and result["action"] == "close" else _closing_message(context, metadata, interview.id)
        if current and current not in new_covered:
            new_covered.append(current)
        new_progress = round(100 * len(new_covered) / max(1, len(all_ids)), 1)
        new_stage = "completed"
        new_current = None
        new_objective = None
        complete = True
        kind = "closing"
    else:
        action = result["action"]
        if action == "advance":
            if current and current not in new_covered:
                new_covered.append(current)
            if len(new_covered) >= len(all_ids):
                message = _closing_message(context, metadata, interview.id)
                new_progress = 100.0
                new_stage = "completed"
                new_current = None
                new_objective = None
                complete = True
                kind = "closing"
            else:
                message = result["question"]
                new_current = result["competency_id"]
                new_objective = result["objective"]
                new_followup_count = 0
                primary_count += 1
                new_progress = round(100 * len(new_covered) / max(1, len(all_ids)), 1)
                complete = False
                kind = "primary_question"
        else:
            message = result["question"]
            new_current = current
            new_objective = result["objective"]
            new_followup_count += 1
            complete = False
            kind = "follow_up"
        new_stage = "completed" if complete else "active"
    if not complete:
        total_count += 1

    now = datetime.now(timezone.utc)
    try:
        values = {
            "turn_sequence": Interview.turn_sequence + 1,
            "current_stage": new_stage,
            "current_competency": new_current,
            "current_objective": new_objective,
            "primary_question_count": primary_count,
            "current_followup_count": new_followup_count,
            "total_question_count": total_count,
            "covered_competencies": new_covered,
            "progress": new_progress,
            "ai_metadata": metadata,
        }
        if complete:
            values.update({"status": "completed", "completed_at": now})
        updated = db.session.execute(update(Interview).where(
            Interview.id == interview.id,
            Interview.status == "in_progress",
            Interview.turn_sequence == interview.turn_sequence,
        ).values(**values).returning(Interview.turn_sequence))
        sequence = updated.scalar_one_or_none()
        if sequence is None:
            db.session.rollback()
            raise InterviewConflict("The interview changed while a question was being prepared. Please retry.")
        db.session.add(InterviewTurn(
            interview_id=interview.id,
            sequence_number=sequence,
            speaker="interviewer",
            message=message,
            turn_metadata={"kind": kind, "competency_id": new_current,
                           "objective": new_objective, "provider": provider_meta},
        ))
        if complete:
            interview.application.application_status = "interview"
        db.session.commit()
        return {"completed": complete, "sequence_number": sequence, "progress": new_progress}
    except (IntegrityError, OperationalError) as exc:
        db.session.rollback()
        raise InterviewConflict("The interview changed while a question was being prepared. Please retry.") from exc
