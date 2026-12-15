# AI provider setup

## Gemini (primary)

Install dependencies with `pip install -r requirements.txt`. Create a Google AI Studio API key and set `GEMINI_API_KEY` on the Flask server only. Set `LLM_PROVIDER=gemini`, choose a model ID in `GEMINI_MODEL`, inspect the selected project's billing tier/rate limits in AI Studio, then set `LLM_GEMINI_BILLING_TIER=free` only when that project is confirmed on the free tier. Google's [model catalog](https://ai.google.dev/gemini-api/docs/models) currently lists `gemini-3.8-flash` and `gemini-3.5-flash-lite` as supported model IDs; the [pricing page](https://ai.google.dev/gemini-api/docs/pricing) shows standard text input/output as free tier for Gemini 3.8 Flash. Access and limits remain project-specific; the docs do not prove that your account is eligible.

## Groq (secondary)

Set `GROQ_API_KEY` on the Flask server. Choose a currently available `GROQ_MODEL` from Groq's [model catalog](https://console.groq.com/docs/models) and check exact access and limits in your [Groq Console](https://console.groq.com/). Set `LLM_GROQ_BILLING_TIER=free` only after confirming the account tier. Enable `LLM_GROQ_FALLBACK_ENABLED=true` only if Gemini is the primary provider and both accounts are confirmed free. The Groq catalog currently lists token prices for models such as GPT OSS 120B and GPT OSS 20B; those must not be assumed free. See [Groq rate limits](https://console.groq.com/docs/rate-limits).

## Environment values

See the root `.env.example`. Required to make generation ready:

- `LLM_PROVIDER=gemini` or `groq`
- `GEMINI_API_KEY` and `GEMINI_MODEL` when Gemini is selected
- `GROQ_API_KEY` and `GROQ_MODEL` when Groq is selected or fallback is enabled
- `LLM_GEMINI_BILLING_TIER=free` and/or `LLM_GROQ_BILLING_TIER=free` after checking the relevant console
- `LLM_GROQ_FALLBACK_ENABLED=false` (default)

Do not put any API key in `frontend/.env`, Vite variables, source files, or browser assets. Keep CI without real keys.

## Optional real-provider checks

`AI_PROVIDER_INTEGRATION=1` enables the optional integration test module. It will make a small actual JSON-generation request and therefore consumes the selected provider's quota. Run only after verifying free-tier eligibility and limits in the provider dashboard. Ordinary unit tests never require credentials. The `/api/ai/status` endpoint verifies model availability through metadata APIs only when a provider is configured and marked free. Its `live_probe_performed` field indicates whether such a metadata request was attempted; it does not prove future free quota or billing eligibility.
