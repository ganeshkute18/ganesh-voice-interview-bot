"""Provider-independent, bounded JSON generation for interview workflows."""
import json
import os
import time
from datetime import datetime, timezone

from flask import current_app, has_app_context
from sqlalchemy import update

from extensions import db
from models import Interview


class InterviewAIError(RuntimeError):
    """Safe public error with a stable machine-readable category."""

    def __init__(self, message="The AI interviewer is temporarily unavailable.", category="unavailable"):
        super().__init__(message)
        self.category = category


class ProviderFailure(RuntimeError):
    def __init__(self, category, status_code=None, retryable=False):
        self.category = category
        self.status_code = status_code
        self.retryable = retryable
        super().__init__(category)


def claim_interview_generation_slot(interview_id, amount=1):
    """Atomically reserve provider attempt slots before external AI work."""
    maximum = max(1, int(_setting("LLM_MAX_REQUESTS_PER_INTERVIEW", 40)))
    amount = max(1, int(amount))
    try:
        result = db.session.execute(
            update(Interview).where(
                Interview.id == interview_id,
                Interview.ai_request_count + amount <= maximum,
            ).values(ai_request_count=Interview.ai_request_count + amount).returning(Interview.ai_request_count)
        )
        slot = result.scalar_one_or_none()
        if slot is None:
            db.session.rollback()
            raise InterviewAIError("This interview has reached its configured AI request limit. Contact the recruiter.", "interview_request_limit")
        db.session.commit()
    except InterviewAIError:
        raise
    except Exception as exc:
        db.session.rollback()
        raise InterviewAIError("The interview could not reserve an AI request. Your progress is saved.", "budget_store_unavailable") from exc


def claim_generation_budget(interview_id):
    """Reserve the maximum bounded calls possible for the selected and fallback providers."""
    retries = min(max(int(_setting("LLM_RETRIES", 1)), 0), 2)
    provider_count = 1 + int(_fallback_allowed(_configured_provider()))
    claim_interview_generation_slot(interview_id, (retries + 1) * provider_count)


def _setting(name, default):
    return current_app.config.get(name, default) if has_app_context() else default


def _provider_error(exc):
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    try:
        status = int(status)
    except (TypeError, ValueError):
        status = None
    text = str(exc).lower()
    if status == 401:
        return ProviderFailure("authentication", status)
    if status == 403:
        return ProviderFailure("permission", status)
    if status == 429 or "quota" in text or "resource_exhausted" in text:
        return ProviderFailure("quota_exhausted", status or 429, retryable=False)
    if status in {408, 504} or "timeout" in text or "timed out" in text:
        return ProviderFailure("timeout", status, retryable=True)
    if status and status >= 500:
        return ProviderFailure("provider_unavailable", status, retryable=True)
    if status and status >= 400:
        return ProviderFailure("provider_rejected", status)
    if isinstance(exc, (json.JSONDecodeError, IndexError, AttributeError, TypeError, ValueError)):
        return ProviderFailure("malformed_response", retryable=True)
    return ProviderFailure("provider_unavailable", status, retryable=True)


def _credential(provider):
    key = _setting(f"{provider.upper()}_API_KEY", os.environ.get(f"{provider.upper()}_API_KEY", ""))
    if not key:
        raise ProviderFailure("missing_api_key")
    tier = str(_setting(f"LLM_{provider.upper()}_BILLING_TIER", "unknown")).strip().lower()
    if tier != "free":
        raise ProviderFailure("free_tier_not_confirmed")
    return key


def _gemini_json(system_prompt, payload, model, max_tokens, timeout):
    key = _credential("gemini")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout * 1000))
    response = client.models.generate_content(
        model=model,
        contents=json.dumps(payload, ensure_ascii=False),
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.3,
            max_output_tokens=max_tokens,
        ),
    )
    text = response.text
    decoded = json.loads(text)
    if not isinstance(decoded, dict):
        raise ValueError("Expected JSON object")
    usage = getattr(response, "usage_metadata", None)
    return decoded, {
        "input_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": getattr(usage, "candidates_token_count", None),
    }


def _groq_json(system_prompt, payload, model, max_tokens, timeout):
    key = _credential("groq")
    from groq import Groq

    client = Groq(api_key=key, timeout=timeout, max_retries=0)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
        max_tokens=max_tokens,
    )
    decoded = json.loads(response.choices[0].message.content)
    if not isinstance(decoded, dict):
        raise ValueError("Expected JSON object")
    usage = getattr(response, "usage", None)
    return decoded, {
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
    }


_ADAPTERS = {"gemini": _gemini_json, "groq": _groq_json}


def _configured_provider():
    provider = str(_setting("LLM_PROVIDER", "gemini")).strip().lower()
    if provider not in _ADAPTERS:
        raise InterviewAIError("The configured AI provider is not supported.", "invalid_provider")
    return provider


def _fallback_allowed(primary):
    return (
        primary == "gemini"
        and bool(_setting("LLM_GROQ_FALLBACK_ENABLED", False))
        and bool(_setting("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", "")))
        and str(_setting("LLM_GROQ_BILLING_TIER", "unknown")).lower() == "free"
    )


def generate_json(system_prompt, payload, max_tokens=None):
    """Generate one JSON object with bounded retries and no automatic paid fallback."""
    max_input = max(1000, int(_setting("LLM_MAX_INPUT_CHARS", 24000)))
    if len(system_prompt) + len(json.dumps(payload, ensure_ascii=False)) > max_input:
        raise InterviewAIError("The interview context exceeds the configured AI input limit.", "input_limit")
    maximum = min(max(64, int(max_tokens or _setting("LLM_MAX_OUTPUT_TOKENS", 2200))),
                  int(_setting("LLM_MAX_OUTPUT_TOKENS", 2200)))
    timeout = min(max(int(_setting("LLM_TIMEOUT_SECONDS", 20)), 2), 60)
    retries = min(max(int(_setting("LLM_RETRIES", 1)), 0), 2)
    primary = _configured_provider()
    attempts = [primary]
    started = time.monotonic()
    last_failure = None
    provider_usage = {}

    for provider_index, provider in enumerate(attempts):
        model = str(_setting(f"{provider.upper()}_MODEL", "")).strip()
        if not model:
            last_failure = ProviderFailure("missing_model")
            continue
        try:
            _credential(provider)
        except ProviderFailure as exc:
            last_failure = exc
            if provider_index == 0 and _fallback_allowed(primary) and exc.category == "missing_api_key":
                attempts.append("groq")
                continue
            break
        adapter = _ADAPTERS[provider]
        for attempt in range(retries + 1):
            usage_row = provider_usage.setdefault(provider, {"requests": 0, "input_tokens": 0, "output_tokens": 0})
            usage_row["requests"] += 1
            try:
                result, usage = adapter(system_prompt, payload, model, maximum, timeout)
                for key in ("input_tokens", "output_tokens"):
                    if isinstance(usage.get(key), int) and usage[key] >= 0:
                        usage_row[key] += usage[key]
                return result, {
                    "provider": provider,
                    "model": model,
                    "attempts": usage_row["requests"],
                    "latency_ms": int((time.monotonic() - started) * 1000),
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "input_tokens": usage_row["input_tokens"],
                    "output_tokens": usage_row["output_tokens"],
                    "provider_usage": provider_usage,
                }
            except ProviderFailure as exc:
                last_failure = exc
            except Exception as exc:  # Provider SDK exception text can contain request data.
                last_failure = _provider_error(exc)
            if not getattr(last_failure, "retryable", False) or attempt >= retries:
                break
            time.sleep(min(0.25 * (attempt + 1), 0.5))
        if provider_index == 0 and _fallback_allowed(primary) and getattr(last_failure, "category", "") in {
            "quota_exhausted", "timeout", "provider_unavailable", "missing_api_key"
        }:
            attempts.append("groq")

    category = getattr(last_failure, "category", "unavailable")
    message = "The AI service is temporarily unavailable. Your interview progress is saved."
    if category == "quota_exhausted":
        message = "The configured AI provider quota is exhausted. Your interview progress is saved."
    elif category == "authentication":
        message = "The configured AI provider rejected its credentials. Contact the recruiter."
    elif category in {"free_tier_not_confirmed", "missing_api_key", "missing_model"}:
        message = "The configured AI provider is not ready. Contact the recruiter."
    elif category == "input_limit":
        message = "The interview context exceeds the configured AI input limit."
    raise InterviewAIError(message, category)


def provider_status():
    """Check provider/model availability using metadata endpoints, never text generation."""
    configured_provider = str(_setting("LLM_PROVIDER", "gemini")).strip().lower()
    provider = configured_provider if configured_provider in _ADAPTERS else "invalid"
    details = {}
    probe_performed = False
    for name in ("gemini", "groq"):
        details[name] = {
            "configured": bool(_setting(f"{name.upper()}_API_KEY", os.environ.get(f"{name.upper()}_API_KEY", ""))),
            "model": str(_setting(f"{name.upper()}_MODEL", "")),
            "free_tier_confirmed": str(_setting(f"LLM_{name.upper()}_BILLING_TIER", "unknown")).lower() == "free",
        }
        details[name]["ready"] = details[name]["configured"] and bool(details[name]["model"])
        details[name]["ready"] = details[name]["ready"] and details[name]["free_tier_confirmed"]
        if details[name]["ready"]:
            try:
                key = _credential(name)
                if name == "gemini":
                    from google import genai
                    from google.genai import types
                    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=5000))
                    client.models.get(model=details[name]["model"])
                else:
                    from groq import Groq
                    client = Groq(api_key=key, max_retries=0, timeout=5)
                    client.models.retrieve(details[name]["model"])
                probe_performed = True
                details[name]["health"] = "available"
            except Exception as exc:
                probe_performed = True
                details[name]["health"] = getattr(_provider_error(exc), "category", "provider_unavailable")
                details[name]["ready"] = False
        else:
            details[name]["health"] = "not_configured_or_free_tier_unconfirmed"
    return {"provider": provider, "zero_cost_mode": True,
            "fallback_enabled": bool(_setting("LLM_GROQ_FALLBACK_ENABLED", False)), "providers": details,
            "live_probe_performed": probe_performed}
