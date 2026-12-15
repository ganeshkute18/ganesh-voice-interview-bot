"""Orchestration for voice transport around the persisted interview engine."""

import hashlib
import os
import tempfile
import time

from flask import current_app

from extensions import db
from models import Interview, InterviewTurn
from services.audio_validation import validate_audio
from services.groq_client import InterviewAIError
from services.speech_to_text import speech_to_text_provider
from services.text_to_speech import text_to_speech_provider


def transcribe_candidate_audio(interview_id, audio_bytes, mimetype, language=None):
    if current_app.config.get("SPEECH_PROVIDER_BILLING_TIER", "unknown") != "free":
        raise InterviewAIError("Speech provider free-tier access is not confirmed. You can type your response instead.", "free_tier_not_confirmed")
    max_bytes = current_app.config.get("VOICE_MAX_AUDIO_BYTES", 5 * 1024 * 1024)
    max_seconds = current_app.config.get("VOICE_MAX_AUDIO_SECONDS", 90)
    audio_format, duration = validate_audio(audio_bytes, mimetype, max_bytes, max_seconds)
    allowed_languages = current_app.config.get("VOICE_SUPPORTED_LANGUAGES", ["en"])
    if language and language not in allowed_languages:
        raise ValueError("This interview does not support the selected transcription language.")
    interview = db.session.get(Interview, interview_id)
    if interview is None or interview.status != "in_progress":
        raise ValueError("This interview is not accepting voice responses.")
    extension = {"webm": "webm", "ogg": "ogg", "wav": "wav", "mp3": "mp3", "mp4": "m4a", "flac": "flac"}[audio_format]
    transcript, metadata = speech_to_text_provider().transcribe(audio_bytes, f"candidate-response.{extension}", language)
    max_response = current_app.config.get("INTERVIEW_MAX_RESPONSE_LENGTH", 12000)
    if len(transcript) > max_response:
        transcript = transcript[:max_response]
    return {
        "transcript": transcript,
        "language": language,
        "duration_seconds": round(duration, 2),
        "metadata": {**metadata, "format": audio_format},
    }


def _speech_cache_path(interview_id, sequence_number, turn):
    model = current_app.config.get("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
    voice = current_app.config.get("GROQ_TTS_VOICE", "troy")
    digest = hashlib.sha256(f"{interview_id}:{sequence_number}:{model}:{voice}:{turn.message}".encode("utf-8")).hexdigest()
    root = os.path.abspath(current_app.config["PRIVATE_UPLOAD_DIR"])
    directory = os.path.join(root, "speech_cache")
    return os.path.join(directory, digest + ".mp3")


def _valid_mp3(audio):
    return isinstance(audio, bytes) and len(audio) >= 16 and (
        audio.startswith(b"ID3") or (len(audio) > 2 and audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0)
    )


def question_audio(interview_id, sequence_number):
    if current_app.config.get("SPEECH_PROVIDER_BILLING_TIER", "unknown") != "free":
        raise InterviewAIError("Speech playback is disabled until free-tier access is confirmed.", "free_tier_not_confirmed")
    interview = db.session.get(Interview, interview_id)
    if interview is None or interview.status not in {"in_progress", "completed"}:
        raise ValueError("This interview does not have a question ready for playback.")
    turn = InterviewTurn.query.filter_by(interview_id=interview_id, sequence_number=sequence_number, speaker="interviewer").first()
    if turn is None:
        raise ValueError("That interviewer question was not found.")
    path = _speech_cache_path(interview_id, sequence_number, turn)
    ttl = current_app.config.get("VOICE_TTS_CACHE_TTL_SECONDS", 86400)
    try:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        if os.path.isfile(path):
            if time.time() - os.path.getmtime(path) <= ttl:
                with open(path, "rb") as cached:
                    cached_audio = cached.read()
                if _valid_mp3(cached_audio):
                    return cached_audio, "audio/mpeg", {"cached": True}
            os.remove(path)
    except OSError:
        # Caching is an optimization. A private-storage issue must not prevent playback.
        pass
    audio, mimetype, metadata = text_to_speech_provider().synthesize(turn.message)
    maximum = current_app.config.get("VOICE_MAX_TTS_BYTES", 5 * 1024 * 1024)
    if mimetype != "audio/mpeg" or not _valid_mp3(audio):
        raise InterviewAIError("The speech provider returned an invalid audio file.")
    if len(audio) > maximum:
        raise InterviewAIError("Generated question audio exceeded the playback limit.")
    temp_path = None
    try:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), prefix=".speech-", suffix=".tmp", delete=False) as temp:
            temp_path = temp.name
            temp.write(audio)
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, path)
    except OSError:
        pass
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
    return audio, mimetype, {**metadata, "cached": False}
