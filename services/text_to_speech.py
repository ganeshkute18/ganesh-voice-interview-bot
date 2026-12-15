"""Text-to-speech provider boundary and Groq implementation."""

from abc import ABC, abstractmethod
import time

from flask import current_app
from groq import Groq

from services.groq_client import InterviewAIError


class TextToSpeechProvider(ABC):
    @abstractmethod
    def synthesize(self, text):
        """Return (audio bytes, MIME type, safe provider metadata)."""


class GroqTextToSpeech(TextToSpeechProvider):
    def synthesize(self, text):
        api_key = current_app.config.get("GROQ_API_KEY")
        if not api_key:
            raise InterviewAIError("Speech playback is not configured.")
        timeout = current_app.config.get("SPEECH_PROVIDER_TIMEOUT_SECONDS", 30)
        retries = current_app.config.get("SPEECH_PROVIDER_RETRIES", 1)
        model = current_app.config.get("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
        voice = current_app.config.get("GROQ_TTS_VOICE", "troy")
        last_error = None
        for attempt in range(retries + 1):
            try:
                client = Groq(api_key=api_key, timeout=timeout, max_retries=0)
                result = client.audio.speech.create(
                    model=model,
                    voice=voice,
                    input=text,
                    response_format="mp3",
                    timeout=timeout,
                )
                audio = result.content
                if not isinstance(audio, bytes) or len(audio) < 16:
                    raise InterviewAIError("Speech playback is unavailable for this question.")
                if not (audio.startswith(b"ID3") or (len(audio) > 2 and audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0)):
                    raise InterviewAIError("The speech provider returned an invalid audio file.")
                return audio, "audio/mpeg", {"provider": "groq", "model": model, "voice": voice}
            except InterviewAIError:
                raise
            except Exception as exc:  # provider exception details may contain sensitive request data
                last_error = exc
                if attempt < retries:
                    time.sleep(min(0.25 * (attempt + 1), 0.5))
        raise InterviewAIError("Speech playback is temporarily unavailable. You can continue by reading the question.") from last_error


def text_to_speech_provider(name=None):
    provider = name or current_app.config.get("TEXT_TO_SPEECH_PROVIDER", "groq")
    configured_adapters = current_app.config.get("TEXT_TO_SPEECH_ADAPTERS", {})
    factory = configured_adapters.get(provider) if isinstance(configured_adapters, dict) else None
    if factory is not None:
        return factory() if callable(factory) else factory
    if provider == "groq":
        return GroqTextToSpeech()
    raise InterviewAIError("The configured text-to-speech provider is not available.")
