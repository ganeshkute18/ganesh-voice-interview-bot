import json
import os
import time
from datetime import datetime, timezone

from flask import current_app, has_app_context
from groq import Groq


class InterviewAIError(RuntimeError):
    """A safe, provider-independent AI error without candidate or prompt content."""


def _setting(name, default):
    return current_app.config.get(name, default) if has_app_context() else default


def generate_json(system_prompt, payload, max_tokens=1800):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise InterviewAIError("AI interview generation is not configured.")
    model = _setting("GROQ_MODEL", os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"))
    timeout = min(max(int(_setting("INTERVIEW_AI_TIMEOUT_SECONDS", 20)), 2), 60)
    retries = min(max(int(_setting("INTERVIEW_AI_RETRIES", 1)), 0), 2)
    started = time.monotonic()
    last_error = None
    for attempt in range(retries + 1):
        try:
            client = Groq(api_key=api_key, timeout=timeout, max_retries=0)
            result = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
                temperature=0.3,
                max_tokens=max_tokens,
            )
            content = result.choices[0].message.content
            decoded = json.loads(content)
            if not isinstance(decoded, dict):
                raise ValueError("Expected a JSON object")
            return decoded, {"provider": "groq", "model": model, "attempts": attempt + 1,
                             "latency_ms": int((time.monotonic() - started) * 1000),
                             "generated_at": datetime.now(timezone.utc).isoformat()}
        except InterviewAIError:
            raise
        except Exception as exc:  # provider exception text can include request details
            last_error = exc
            if attempt < retries:
                time.sleep(min(0.25 * (attempt + 1), 0.5))
    raise InterviewAIError("The AI interviewer is temporarily unavailable.") from last_error
