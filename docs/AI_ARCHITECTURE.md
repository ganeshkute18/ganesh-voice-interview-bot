# AI provider architecture

The Flask application uses one server-side JSON generation boundary in `services/llm_client.py`. `LLM_PROVIDER` selects Gemini or Groq, model names come only from environment configuration, and provider SDKs are loaded lazily. Google uses the official `google-genai` SDK; Groq uses its official Python SDK. The API keys are never sent to the browser.

Gemini is the default provider. Groq fallback is disabled by default and can be enabled only when `GROQ_API_KEY`, `GROQ_MODEL`, and `LLM_GROQ_BILLING_TIER=free` are explicitly configured. It is used only after Gemini quota exhaustion, timeout, unavailable service, or a missing primary key. Authentication and permission failures do not trigger fallback. There is no automatic paid endpoint or model switch.

In zero-cost mode, every provider invocation checks an operator-supplied free-tier setting. The setting is an explicit assertion, not an API supplied proof of account billing status. The recruiter AI status endpoint probes model metadata (not text generation) and reports configured/available health without sending candidate content. Check the provider dashboard yourself before changing the tier setting. For guaranteed no API spending, keep billing disabled on both provider projects and do not use paid account credentials.

The interview state machine remains authoritative. LLM output is JSON-decoded, validated by schema-specific validators, and translated only into allowed server-side actions. It cannot change status, authorization, completion rules, or IDs. Planner, opening-question, progression, and evaluation prompts treat job/resume/answer text as untrusted data. Interview progression remains transactional and persisted in the existing `Interview` and `InterviewTurn` tables.

Provider metadata records provider, configured model, request attempts, latency, timestamps, and reported token counts. It never stores prompts, output bodies, API keys, or candidate data. Usage counters and a per-interview atomic request budget are persisted. Input characters and output tokens, question count, duration, follow-ups, and candidate invitation requests are bounded.

The evaluation endpoint creates an editable AI draft after a completed interview. It uses only the interview's candidate answers plus job criteria; each non-empty evidence excerpt must exactly occur in a sanitized answer, and scores without evidence are rejected. AI output is never a hiring decision. Recruiters can revise and save the assessment; the `ai_draft` marker is cleared when they save.

Speech remains a separate provider-independent boundary. In zero-cost mode, STT/TTS is disabled unless the speech provider's free tier has been manually confirmed. Current Groq speech model endpoints are priced in the provider catalog, so do not mark them free without checking your account terms. Typed interview responses remain available and raw candidate audio is not retained.

## Error handling

401/403, 429/quota, transient 5xx, timeouts, malformed JSON, invalid schema, missing credentials, and unconfirmed free-tier configuration become safe user-facing messages. Provider response text is not included in responses or logs. Retries are bounded and default to zero for the LLM to limit quota use. The candidate's saved response is committed before subsequent question generation; if generation fails, the candidate can retry without losing that answer.

## Tests

Normal test suites mock provider calls. Optional live provider tests are separate and require explicit credentials; see [AI Provider Setup](AI_PROVIDER_SETUP.md). No actual account eligibility is inferred by the app.
