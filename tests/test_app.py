import io
import tempfile
import unittest
from unittest.mock import patch

import app
from extensions import db
from models import User


class InterviewRequestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.test_app = app.create_app({
            "TESTING": True,
            "SECRET_KEY": "test-secret-key",
            "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
            "WTF_CSRF_ENABLED": True,
            "PRIVATE_UPLOAD_DIR": self.temp.name,
        })
        with self.test_app.app_context():
            db.create_all()
        self.client = self.test_app.test_client()
        self.csrf = self.client.get("/api/auth/csrf").get_json()["data"]["csrf_token"]
        self.headers = {"X-CSRFToken": self.csrf}

    def tearDown(self):
        with self.test_app.app_context():
            db.session.remove()
            db.drop_all()
            db.engine.dispose()
        self.temp.cleanup()

    def test_chat_requires_request_scoped_context(self):
        response = self.client.post("/chat", json={"message": "Hello"}, headers=self.headers)

        self.assertEqual(response.status_code, 400)
        self.assertIn("resume", response.get_json()["error"].lower())

    def test_legacy_interview_page_exposes_csrf_for_its_same_origin_requests(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"const csrfToken =", response.data)

    def test_chat_passes_its_own_job_and_resume_to_groq(self):
        captured = {}

        class Completions:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)

                class Choice:
                    message = type("Message", (), {"content": "Tell me about your project."})()

                return type("Response", (), {"choices": [Choice()]})()

        fake_client = type("Client", (), {"chat": type("Chat", (), {"completions": Completions})()})()
        payload = {
            "message": "I built a service.",
            "history": [],
            "resume_text": "Candidate A: Python engineer",
            "job": {"role": "Backend Engineer", "description": "Build APIs", "skills": ["Python"]},
        }

        with patch.object(app, "get_groq_client", return_value=fake_client):
            response = self.client.post("/chat", json=payload, headers=self.headers)

        self.assertEqual(response.status_code, 200)
        prompt = captured["messages"][0]["content"]
        self.assertIn("Candidate A", prompt)
        self.assertIn("Backend Engineer", prompt)

    def test_resume_upload_rejects_unsupported_extension(self):
        response = self.client.post(
            "/upload_resume",
            data={"file": (io.BytesIO(b"not a resume"), "resume.txt")},
            content_type="multipart/form-data",
            headers=self.headers,
        )

        self.assertEqual(response.status_code, 400)

    def test_oversized_request_has_json_error(self):
        response = self.client.post(
            "/upload_resume",
            data={"file": (io.BytesIO(b"x" * (10 * 1024 * 1024 + 1)), "resume.pdf")},
            content_type="multipart/form-data",
            headers=self.headers,
        )

        self.assertEqual(response.status_code, 413)
        self.assertIn("10 MB", response.get_json()["error"]["message"])

    def test_password_is_hashed(self):
        user = User(name="Test Recruiter", email="test@example.com", role="recruiter")
        user.set_password("correct horse battery")

        self.assertNotEqual(user.password_hash, "correct horse battery")
        self.assertTrue(user.check_password("correct horse battery"))
        self.assertFalse(user.check_password("wrong password"))


if __name__ == "__main__":
    unittest.main()
