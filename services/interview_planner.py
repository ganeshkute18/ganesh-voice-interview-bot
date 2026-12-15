from flask import current_app

from services.groq_client import InterviewAIError, generate_json
from services.llm_client import claim_generation_budget
from services.interview_context import build_context
from services.interview_prompts import PLAN_SYSTEM_PROMPT
from services.interview_validation import InterviewValidationError, validate_plan


def create_plan(interview):
    job = interview.job
    if not isinstance(job.description, str) or len(job.description.strip()) < 20:
        raise InterviewValidationError("Add a complete job description before preparing an AI interview.")
    if not isinstance(interview.candidate.resume_text, str) or len(interview.candidate.resume_text.strip()) < 40:
        raise InterviewValidationError("A readable candidate resume is required before preparing an AI interview.")
    duration = min(job.interview_duration or 30, current_app.config.get("INTERVIEW_MAX_DURATION_MINUTES", 180))
    context = build_context(interview)
    for attempt in range(2):
        if attempt:
            context["validation_note"] = "The previous response failed the plan schema. Return a corrected plan with the exact required fields and only job-related competencies."
        claim_generation_budget(interview.id)
        raw, metadata = generate_json(PLAN_SYSTEM_PROMPT, context, max_tokens=2200)
        try:
            plan = validate_plan(raw, duration)
            return plan, metadata
        except InterviewValidationError as exc:
            if attempt:
                raise InterviewAIError("The AI planner returned an invalid interview plan.", "invalid_structured_output") from exc
    raise InterviewAIError("The AI planner returned an invalid interview plan.", "invalid_structured_output")
