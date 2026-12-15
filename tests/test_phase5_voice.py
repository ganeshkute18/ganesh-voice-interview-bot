import io
import os
import tempfile
import unittest
import uuid
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from app import create_app
from extensions import db, limiter
from models import Candidate, Interview, InterviewTurn
from services.groq_client import InterviewAIError
from services.audio_validation import AudioValidationError, validate_audio
from tests.test_phase4_ai import ADVANCE, FOLLOWUP, META, OPENING, PLAN


def wav_audio(seconds=1):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x01\x00" * 16000 * seconds)
    return output.getvalue()


def ebml_element(element_id, payload):
    size = len(payload)
    if size < 127:
        encoded_size = bytes([0x80 | size])
    elif size < 16383:
        value = 0x4000 | size
        encoded_size = value.to_bytes(2, "big")
    else:
        raise ValueError("test EBML element is too large")
    return element_id + encoded_size + payload


def webm_without_duration(seconds_tick=1500):
    ebml_header = ebml_element(b"\x1a\x45\xdf\xa3", b"")
    info = ebml_element(b"\x15\x49\xa9\x66", b"")
    timestamp = ebml_element(b"\xe7", b"\x00")
    block_payload = b"\x81" + int(seconds_tick).to_bytes(2, "big", signed=True) + b"\x80\x00"
    simple_block = ebml_element(b"\xa3", block_payload)
    cluster = ebml_element(b"\x1f\x43\xb6\x75", timestamp + simple_block)
    return ebml_header + ebml_element(b"\x18\x53\x80\x67", info + cluster)


class FakeStt:
    def __init__(self, text="I designed and supported the service API."):
        self.text = text
        self.calls = 0

    def transcribe(self, audio_bytes, filename, language=None):
        self.calls += 1
        return self.text, {"provider": "mock-stt", "model": "mock-whisper"}


class FakeTts:
    def __init__(self, audio=b"ID3" + (b"audio-content-" * 4)):
        self.audio = audio
        self.calls = 0

    def synthesize(self, text):
        self.calls += 1
        return self.audio, "audio/mpeg", {"provider": "mock-tts", "model": "mock-voice", "voice": "test"}


class PhaseFiveVoiceTests(unittest.TestCase):
    def setUp(self):
        limiter.reset()
        self.temp = tempfile.TemporaryDirectory()
        self.private_dir = Path(self.temp.name) / "private"
        self.app = create_app({
            "TESTING": True,
            "SECRET_KEY": "phase-five-voice-tests-only",
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{self.temp.name.replace(chr(92), '/')}/phase5.db",
            "WTF_CSRF_ENABLED": True,
            "PRIVATE_UPLOAD_DIR": str(self.private_dir),
            "INTERVIEW_AI_ENABLED": True,
            "VOICE_MAX_AUDIO_BYTES": 128 * 1024,
            "VOICE_MAX_AUDIO_SECONDS": 2,
            "VOICE_SUPPORTED_LANGUAGES": ["en", "hi"],
            "VOICE_DEFAULT_LANGUAGE": "en",
            "SPEECH_PROVIDER_BILLING_TIER": "free",
        })
        with self.app.app_context():
            db.create_all()
        self.recruiter = self.app.test_client()
        self.csrf = self.recruiter.get("/api/auth/csrf").get_json()["data"]["csrf_token"]
        self.headers = {"X-CSRFToken": self.csrf}
        registration = self.recruiter.post("/api/auth/register", json={
            "name": "Voice Test Recruiter", "email": "voice-recruiter@example.test",
            "password": "a sufficiently long password",
        }, headers=self.headers)
        self.assertEqual(registration.status_code, 201)

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()
            db.engine.dispose()
        self.temp.cleanup()

    def invitation(self, email="voice-candidate@example.test"):
        job = self.recruiter.post("/api/jobs", json={
            "title": "Platform Engineer", "department": "Platform",
            "description": "Design secure APIs and operate reliable services.",
            "required_skills": ["Python", "REST APIs", "PostgreSQL"], "interview_duration": 24,
        }, headers=self.headers).get_json()["data"]
        candidate = self.recruiter.post("/api/candidates", json={
            "name": "Voice Candidate", "email": email, "experience": "5 years", "skills": ["Python"],
        }, headers=self.headers).get_json()["data"]
        with self.app.app_context():
            record = db.session.get(Candidate, candidate["id"])
            record.resume_text = "Designed a payment API and improved request retry safety."
            db.session.commit()
        application = self.recruiter.post(f"/api/candidates/{candidate['id']}/applications", json={
            "job_id": job["id"],
        }, headers=self.headers).get_json()["data"]
        invitation = self.recruiter.post("/api/interviews", json={"application_id": application["id"]}, headers=self.headers)
        self.assertEqual(invitation.status_code, 201, invitation.get_data(as_text=True))
        data = invitation.get_json()["data"]
        return data["id"], data["invitation_token"]

    @staticmethod
    def auth(token):
        return {"Authorization": f"Bearer {token}"}

    def start(self, interview_id, token):
        with patch("services.interview_planner.generate_json", return_value=(PLAN, META)), patch(
            "services.interview_engine.generate_json", return_value=(OPENING, META),
        ):
            response = self.recruiter.post(f"/candidate-api/interviews/{interview_id}/start", json={}, headers=self.auth(token))
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))

    def post_audio(self, client, interview_id, token, data=None, mime="audio/wav", language="en"):
        payload = data if data is not None else wav_audio()
        return client.post(
            f"/candidate-api/interviews/{interview_id}/transcription",
            data={"audio": (io.BytesIO(payload), "response.wav", mime), "language": language},
            headers=self.auth(token), content_type="multipart/form-data",
        )

    def test_voice_transcript_and_text_fallback_share_ordered_interview_history(self):
        interview_id, token = self.invitation()
        self.start(interview_id, token)
        client = self.app.test_client()
        stt = FakeStt()
        with patch("services.voice_interview.speech_to_text_provider", return_value=stt):
            transcribed = self.post_audio(client, interview_id, token)
        self.assertEqual(transcribed.status_code, 200, transcribed.get_data(as_text=True))
        result = transcribed.get_json()["data"]
        self.assertEqual(result["transcript"], stt.text)
        self.assertNotIn("confidence", result)
        self.assertFalse(any(self.private_dir.rglob("candidate-response.*")))

        voice_id = str(uuid.uuid4())
        with patch("services.interview_engine.generate_json", return_value=(FOLLOWUP, META)):
            voice_response = client.post(f"/candidate-api/interviews/{interview_id}/responses", json={
                "message": result["transcript"], "client_turn_id": voice_id, "voice_receipt": result["voice_receipt"],
            }, headers=self.auth(token))
        self.assertEqual(voice_response.status_code, 201, voice_response.get_data(as_text=True))
        voice_turn = self.recruiter.get(f"/api/interviews/{interview_id}").get_json()["data"]["turns"][1]
        self.assertEqual(voice_turn["turn_metadata"]["source"], "voice")

        text_id = str(uuid.uuid4())
        with patch("services.interview_engine.generate_json", return_value=(ADVANCE, META)):
            text_response = client.post(f"/candidate-api/interviews/{interview_id}/responses", json={
                "message": "I used an idempotency key to make retries safe.", "client_turn_id": text_id,
            }, headers=self.auth(token))
        self.assertEqual(text_response.status_code, 201, text_response.get_data(as_text=True))
        details = self.recruiter.get(f"/api/interviews/{interview_id}").get_json()["data"]
        self.assertEqual([turn["sequence_number"] for turn in details["turns"]], list(range(1, 6)))
        self.assertEqual(details["turns"][3]["turn_metadata"]["source"], "text")
        duplicate = client.post(f"/candidate-api/interviews/{interview_id}/responses", json={
            "message": result["transcript"], "client_turn_id": voice_id, "voice_receipt": result["voice_receipt"],
        }, headers=self.auth(token))
        self.assertEqual(duplicate.status_code, 200)
        self.assertTrue(duplicate.get_json()["data"]["idempotent"])

    def test_audio_validation_rejects_format_size_duration_and_language(self):
        interview_id, token = self.invitation()
        self.start(interview_id, token)
        client = self.app.test_client()
        stt = FakeStt()
        with patch("services.voice_interview.speech_to_text_provider", return_value=stt):
            unsupported = self.post_audio(client, interview_id, token, b"not audio", mime="audio/wav")
            self.assertEqual(unsupported.status_code, 400)
            empty = self.post_audio(client, interview_id, token, b"", mime="audio/wav")
            self.assertEqual(empty.status_code, 400)
            self.app.config["VOICE_MAX_AUDIO_BYTES"] = 1024
            too_large = self.post_audio(client, interview_id, token, wav_audio(), mime="audio/wav")
            self.assertEqual(too_large.status_code, 400)
            self.app.config["VOICE_MAX_AUDIO_BYTES"] = 128 * 1024
            long_audio = self.post_audio(client, interview_id, token, wav_audio(seconds=3))
            self.assertEqual(long_audio.status_code, 400)
            invalid_language = self.post_audio(client, interview_id, token, language="zz")
            self.assertEqual(invalid_language.status_code, 400)
        self.assertEqual(stt.calls, 0)

    def test_webm_duration_validation_handles_recorded_files_with_or_without_duration_metadata(self):
        mime = "audio/webm"
        media_type, duration = validate_audio(webm_without_duration(), mime, 1024 * 1024, 2)
        self.assertEqual(media_type, "webm")
        self.assertGreaterEqual(duration, 1.5)
        with self.assertRaises(AudioValidationError):
            validate_audio(webm_without_duration(seconds_tick=2500), mime, 1024 * 1024, 2)

    def test_provider_failure_preserves_interview_state_and_audio_never_persists(self):
        interview_id, token = self.invitation()
        self.start(interview_id, token)
        client = self.app.test_client()

        class FailedStt:
            def transcribe(self, *_args, **_kwargs):
                raise InterviewAIError("provider timeout")

        with patch("services.voice_interview.speech_to_text_provider", return_value=FailedStt()):
            failed = self.post_audio(client, interview_id, token)
        self.assertEqual(failed.status_code, 503)
        state = client.get(f"/candidate-api/interviews/{interview_id}", headers=self.auth(token)).get_json()["data"]
        self.assertEqual(len(state["turns"]), 1)
        self.assertEqual(state["turns"][0]["speaker"], "interviewer")
        self.assertFalse(any(path.is_file() for path in self.private_dir.rglob("*")))

    def test_invitation_authorization_expiration_revocation_and_rate_limit(self):
        interview_id, token = self.invitation()
        other_id, _other_token = self.invitation("second-voice@example.test")
        client = self.app.test_client()
        self.assertEqual(self.post_audio(client, interview_id, "invalid-token").status_code, 404)
        self.assertEqual(client.post(f"/candidate-api/interviews/{other_id}/transcription", data={}, headers=self.auth(token)).status_code, 404)
        with self.app.app_context():
            interview = db.session.get(Interview, interview_id)
            interview.invitation_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
            db.session.commit()
        self.assertEqual(client.get(f"/candidate-api/interviews/{interview_id}/voice-config", headers=self.auth(token)).status_code, 410)

        limiter.reset()
        fresh_id, fresh_token = self.invitation("rate-limit@example.test")
        self.start(fresh_id, fresh_token)
        fake = FakeStt()
        with patch("services.voice_interview.speech_to_text_provider", return_value=fake):
            responses = [self.post_audio(client, fresh_id, fresh_token) for _ in range(6)]
        self.assertIn(responses[-1].status_code, (200, 429))
        self.assertEqual(responses[-1].status_code, 429)
        self.assertEqual(fake.calls, 5)

    def test_question_audio_is_private_cached_and_failure_does_not_change_turns(self):
        interview_id, token = self.invitation()
        self.start(interview_id, token)
        client = self.app.test_client()
        self.assertEqual(client.post(f"/candidate-api/interviews/{interview_id}/questions/1/audio").status_code, 404)
        bad_response = FakeTts(audio=b"not an mp3 response" * 3)
        with patch("services.voice_interview.text_to_speech_provider", return_value=bad_response):
            invalid_provider_audio = client.post(f"/candidate-api/interviews/{interview_id}/questions/1/audio", headers=self.auth(token))
        self.assertEqual(invalid_provider_audio.status_code, 503)
        self.assertEqual(len(self.recruiter.get(f"/api/interviews/{interview_id}").get_json()["data"]["turns"]), 1)

        tts = FakeTts()
        with patch("services.voice_interview.text_to_speech_provider", return_value=tts):
            first = client.post(f"/candidate-api/interviews/{interview_id}/questions/1/audio", headers=self.auth(token))
            second = client.post(f"/candidate-api/interviews/{interview_id}/questions/1/audio", headers=self.auth(token))
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.mimetype, "audio/mpeg")
        self.assertEqual(first.headers["Cache-Control"], "private, no-store")
        self.assertEqual(second.data, first.data)
        self.assertEqual(tts.calls, 1)
        cache_files = list((self.private_dir / "speech_cache").glob("*.mp3"))
        self.assertEqual(len(cache_files), 1)
        os.utime(cache_files[0], (0, 0))
        replacement_tts = FakeTts(b"ID3" + b"replacement-audio" * 2)
        with patch("services.voice_interview.text_to_speech_provider", return_value=replacement_tts):
            regenerated = client.post(f"/candidate-api/interviews/{interview_id}/questions/1/audio", headers=self.auth(token))
        self.assertEqual(regenerated.status_code, 200)
        self.assertEqual(replacement_tts.calls, 1)

        revoked_id, revoked_token = self.invitation("revoked-voice@example.test")
        with self.app.app_context():
            revoked = db.session.get(Interview, revoked_id)
            revoked.invitation_revoked_at = datetime.now(timezone.utc)
            db.session.commit()
        limiter.reset()
        denied = client.post(f"/candidate-api/interviews/{revoked_id}/questions/1/audio", headers=self.auth(revoked_token))
        self.assertEqual(denied.status_code, 410)

    def test_completed_interview_rejects_recordings(self):
        interview_id, token = self.invitation()
        self.start(interview_id, token)
        with self.app.app_context():
            interview = db.session.get(Interview, interview_id)
            interview.status = "completed"
            interview.completed_at = datetime.now(timezone.utc)
            db.session.commit()
        denied = self.post_audio(self.app.test_client(), interview_id, token)
        self.assertEqual(denied.status_code, 409)

    def test_candidate_can_finish_the_full_interview_by_voice_and_resume_after_refresh(self):
        interview_id, token = self.invitation()
        self.start(interview_id, token)
        client = self.app.test_client()
        stt = FakeStt("I built a secure service and made retries idempotent.")
        provider = patch("services.voice_interview.speech_to_text_provider", return_value=stt)
        with provider:
            for next_output, turn_id in [(FOLLOWUP, str(uuid.uuid4())), (ADVANCE, str(uuid.uuid4())),
                                         ({"action": "close", "closing_message": "Thank you for your time. This interview is complete."}, str(uuid.uuid4()))]:
                transcribed = self.post_audio(client, interview_id, token)
                self.assertEqual(transcribed.status_code, 200, transcribed.get_data(as_text=True))
                transcript = transcribed.get_json()["data"]
                with patch("services.interview_engine.generate_json", return_value=(next_output, META)):
                    submitted = client.post(f"/candidate-api/interviews/{interview_id}/responses", json={
                        "message": transcript["transcript"], "client_turn_id": turn_id,
                        "voice_receipt": transcript["voice_receipt"],
                    }, headers=self.auth(token))
                self.assertEqual(submitted.status_code, 201, submitted.get_data(as_text=True))
                if next_output is FOLLOWUP:
                    resumed = client.post(f"/candidate-api/interviews/{interview_id}/start", json={}, headers=self.auth(token))
                    self.assertEqual(resumed.status_code, 200, resumed.get_data(as_text=True))
                    restored = client.get(f"/candidate-api/interviews/{interview_id}", headers=self.auth(token)).get_json()["data"]
                    self.assertEqual(len(restored["turns"]), 3)
                    self.assertEqual(restored["turns"][-1]["message"], FOLLOWUP["question"])
        state = client.get(f"/candidate-api/interviews/{interview_id}", headers=self.auth(token)).get_json()["data"]
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["turns"][-1]["message"], "Thank you for your time. This interview is complete.")
        self.assertEqual([turn["sequence_number"] for turn in state["turns"]], list(range(1, 8)))
        self.assertEqual(stt.calls, 3)


if __name__ == "__main__":
    unittest.main()
