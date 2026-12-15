"""Speech-to-text provider boundary and Groq implementation."""

from abc import ABC, abstractmethod
import time

from flask import current_app
from groq import Groq

from services.groq_client import InterviewAIError


class SpeechToTextProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_bytes, filename, language=None):
        """Return transcript text plus provider-supplied metadata only."""


class GroqSpeechToText(SpeechToTextProvider):
    def transcribe(self, audio_bytes, filename, language=None):
        api_key = current_app.config.get("GROQ_API_KEY")
        if not api_key:
            raise InterviewAIError("Speech transcription is not configured.")
        timeout = current_app.config.get("SPEECH_PROVIDER_TIMEOUT_SECONDS", 30)
        retries = current_app.config.get("SPEECH_PROVIDER_RETRIES", 1)
        last_error = None
        for attempt in range(retries + 1):
            try:
                client = Groq(api_key=api_key, timeout=timeout, max_retries=0)
                options = {
                    "file": (filename, audio_bytes),
                    "model": current_app.config.get("GROQ_STT_MODEL", "whisper-large-v3-turbo"),
                    "response_format": "json",
                    "temperature": 0,
                }
                if language:
                    options["language"] = language
                result = client.audio.transcriptions.create(**options)
                text = result.text if isinstance(result.text, str) else ""
                if not text.strip():
                    raise InterviewAIError("We could not recognize speech in that recording. Please try again or type your response.")
                metadata = {"provider": "groq", "model": current_app.config.get("GROQ_STT_MODEL", "whisper-large-v3-turbo")}
                # Do not manufacture confidence. JSON transcription does not supply it.
                return text.strip(), metadata
            except InterviewAIError:
                raise
            except Exception as exc:  # provider exception details may contain sensitive request data
                last_error = exc
                if attempt < retries:
                    time.sleep(min(0.25 * (attempt + 1), 0.5))
        raise InterviewAIError("Speech transcription is temporarily unavailable. You can type your response instead.") from last_error


def speech_to_text_provider(name=None):
    provider = name or current_app.config.get("SPEECH_TO_TEXT_PROVIDER", "groq")
    configured_adapters = current_app.config.get("SPEECH_TO_TEXT_ADAPTERS", {})
    factory = configured_adapters.get(provider) if isinstance(configured_adapters, dict) else None
    if factory is not None:
        return factory() if callable(factory) else factory
    if provider == "groq":
        return GroqSpeechToText()
    raise InterviewAIError("The configured speech-to-text provider is not available.")
