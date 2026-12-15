# AI cost and quota controls

The application enforces zero-cost mode in code; there is no configuration switch to enable paid usage. LLM or speech requests are rejected unless the corresponding billing-tier environment value is explicitly set to `free`. This is a deployment assertion; the provider does not expose a reliable billing-tier attestation in the generation response. Keep paid billing disabled on the provider account for the strongest no-charge guarantee. No account was accessible to verify the project's tier here.

Controls applied before or during generation:

- Selectable provider and model; no runtime model upgrade or automatic paid fallback.
- Groq fallback is off unless explicitly enabled and a Groq key/model/free-tier assertion are present.
- Request timeout is clamped to 2–60 seconds; retries are clamped to 0–2 and default to zero.
- Per-call input is bounded by `LLM_MAX_INPUT_CHARS` (default 24,000) and output by `LLM_MAX_OUTPUT_TOKENS` (default 2,200).
- Each interview has an atomic provider-request ceiling (`LLM_MAX_REQUESTS_PER_INTERVIEW`, default 40). Before a generation, the service reserves the maximum bounded retry/fallback attempts that could be made; unused reservations are intentionally not refunded. Failed provider work therefore cannot exceed the ceiling through retries or races.
- The existing interview state machine caps duration, question count, and follow-ups. Candidate invitation AI endpoints share a per-token daily limit. Evaluation generation has a recruiter rate limit.
- Usage aggregates per interview track provider requests and provider-reported input/output tokens without recording prompts or answers.
- On quota exhaustion or outage, no paid provider is selected automatically; the candidate's already-saved response remains available for retry.

Gemini quotas are applied per project and vary by model and usage tier; check AI Studio's [rate-limit/usage dashboard](https://aistudio.google.com/rate-limit). Google's [pricing docs](https://ai.google.dev/gemini-api/docs/pricing) list free input/output for selected Gemini models, while availability is restricted to certain models and accounts. Free-tier request data may be used to improve Google products under the applicable terms; review Google's [terms](https://ai.google.dev/gemini-api/docs/terms) before sending resumes or answers.

Groq [rate limits](https://console.groq.com/docs/rate-limits) are organization/model-specific and differ by tier. Its current [model catalog](https://console.groq.com/docs/models) lists prices for several models. Provider rate-limit responses do not provide a guarantee that a key is free or that usage will not be billed under a paid account.

The current Groq STT/TTS models are priced APIs. In zero-cost mode, speech recording and playback config is returned as disabled unless `SPEECH_PROVIDER_BILLING_TIER=free` is explicitly set. A text fallback always remains. Azure for Students credits are not automatically applied; this implementation does not provision Azure resources or invoke Azure services.
