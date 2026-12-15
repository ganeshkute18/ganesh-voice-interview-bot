import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from app import create_app
from extensions import db, limiter
from models import Application, Candidate, Interview, Job, User


class PhaseEightCandidateExperienceTests(unittest.TestCase):
    def setUp(self):
        limiter.reset()
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app({
            "TESTING": True,
            "SECRET_KEY": "phase-eight-candidate-tests",
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{self.temp.name.replace(chr(92), '/')}/phase8.db",
            "WTF_CSRF_ENABLED": True,
            "LLM_PROVIDER": "gemini",
            "SPEECH_TO_TEXT_PROVIDER": "groq",
            "SPEECH_PROVIDER_BILLING_TIER": "free",
        })
        with self.app.app_context():
            db.create_all()
            recruiter = User(name="Candidate Recruiter", email="candidate-owner@example.test")
            recruiter.set_password("a sufficiently long password")
            db.session.add(recruiter)
            db.session.flush()
            job = Job(recruiter_id=recruiter.id, title="Synthetic Analyst",
                      description="Analyze realistic synthetic service evidence.",
                      required_skills=["Analysis"], interview_duration=30)
            candidate = Candidate(recruiter_id=recruiter.id, name="Synthetic Candidate",
                                  email="synthetic-candidate@example.test",
                                  resume_text="Built and tested a synthetic service with documented retry behavior.")
            db.session.add_all([job, candidate])
            db.session.flush()
            application = Application(candidate_id=candidate.id, job_id=job.id,
                                      recruiter_id=recruiter.id, application_status="interview")
            db.session.add(application)
            db.session.flush()
            raw_token = "phase8validtoken"
            interview = Interview(candidate_id=candidate.id, job_id=job.id,
                                  application_id=application.id,
                                  invitation_token_hash="phase8" * 8,
                                  invitation_expires_at=datetime.now(timezone.utc) + timedelta(days=2),
                                  status="invited")
            db.session.add(interview)
            db.session.commit()
            self.interview_id = interview.id
            self.raw_token = raw_token
            import hashlib
            interview.invitation_token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
            db.session.commit()

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()
            db.engine.dispose()
        self.temp.cleanup()

    @staticmethod
    def bearer(token):
        return {"Authorization": f"Bearer {token}"}

    def test_valid_invitation_exposes_safe_context_and_privacy(self):
        client = self.app.test_client()
        response = client.get(
            f"/candidate-api/interviews/{self.interview_id}",
            headers=self.bearer(self.raw_token),
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()["data"]
        self.assertEqual(data["candidate_name"], "Synthetic Candidate")
        self.assertEqual(data["job"]["title"], "Synthetic Analyst")
        self.assertFalse(data["privacy"]["raw_audio_retained"])
        self.assertEqual(data["privacy"]["text_answers_processed_by"], "gemini")
        self.assertEqual(data["privacy"]["voice_audio_processed_by"], "groq")
        serialized = response.get_data(as_text=True)
        self.assertNotIn("GEMINI_API_KEY", serialized)
        self.assertNotIn("GROQ_API_KEY", serialized)

    def test_invalid_expired_and_completed_invitations_are_denied(self):
        client = self.app.test_client()
        invalid = client.get(
            f"/candidate-api/interviews/{self.interview_id}",
            headers=self.bearer("wrong-token"),
        )
        self.assertEqual(invalid.status_code, 404)

        with self.app.app_context():
            interview = db.session.get(Interview, self.interview_id)
            interview.invitation_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
            db.session.commit()
        expired = client.get(
            f"/candidate-api/interviews/{self.interview_id}",
            headers=self.bearer(self.raw_token),
        )
        self.assertEqual(expired.status_code, 410)

        with self.app.app_context():
            interview = db.session.get(Interview, self.interview_id)
            interview.invitation_expires_at = datetime.now(timezone.utc) + timedelta(days=1)
            interview.status = "completed"
            db.session.commit()
        completed = client.get(
            f"/candidate-api/interviews/{self.interview_id}",
            headers=self.bearer(self.raw_token),
        )
        self.assertEqual(completed.status_code, 200)
        self.assertEqual(completed.get_json()["data"]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
