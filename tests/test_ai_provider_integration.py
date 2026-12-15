"""Opt-in, quota-consuming provider smoke test; skipped in ordinary CI."""
import os
import unittest

from app import create_app
from services.llm_client import InterviewAIError, generate_json


def _live_test_is_configured():
    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
    prefix = provider.upper()
    return (os.environ.get("AI_PROVIDER_INTEGRATION") == "1"
            and provider in {"gemini", "groq"}
            and os.environ.get(f"LLM_{prefix}_BILLING_TIER", "").lower() == "free"
            and bool(os.environ.get(f"{prefix}_API_KEY"))
            and bool(os.environ.get(f"{prefix}_MODEL")))


@unittest.skipUnless(
    _live_test_is_configured(),
    "Set AI_PROVIDER_INTEGRATION=1 and confirm the selected provider's free-tier eligibility to run this quota-consuming test.",
)
class LiveProviderIntegrationTests(unittest.TestCase):
    def test_selected_free_tier_provider_json_generation(self):
        provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
        prefix = provider.upper()
        application = create_app({
            "TESTING": True,
            "LLM_PROVIDER": provider,
            f"{prefix}_API_KEY": os.environ[f"{prefix}_API_KEY"],
            f"{prefix}_MODEL": os.environ[f"{prefix}_MODEL"],
            f"LLM_{prefix}_BILLING_TIER": "free",
            "LLM_RETRIES": 0,
            "LLM_MAX_INPUT_CHARS": 1000,
            "LLM_MAX_OUTPUT_TOKENS": 64,
        })
        with application.app_context():
            result, metadata = generate_json(
                'Return JSON only with a boolean field "ok" set to true.',
                {"task": "Return the requested JSON object."},
                max_tokens=64,
            )
        self.assertEqual(result.get("ok"), True)
        self.assertEqual(metadata["provider"], provider)


if __name__ == "__main__":
    unittest.main()
