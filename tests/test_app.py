import io
import tempfile
import unittest
from unittest.mock import patch

import app
from extensions import db, limiter
from models import User


class InterviewRequestTests(unittest.TestCase):
    def setUp(self):
        limiter.reset()
        self.temp = tempfile.TemporaryDirectory()
        self.test_app = app.create_app({
            "TESTING": True,
            "SECRET_KEY": "test-secret-key",
            "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
            "WTF_CSRF_ENABLED": True,
            "PRIVATE_UPLOAD_DIR": f"{self.temp.name}/uploads",
        })
        with self.test_app.app_context():
            db.create_all()
        self.client = self.test_app.test_client()
        self.csrf = self.client.get("/api/auth/csrf").get_json()["data"]["csrf_token"]
        self.headers = {"X-CSRFToken": self.csrf}
        self.client.post("/api/auth/register", json={
            "name": "Legacy Recruiter", "email": "legacy@example.com",
            "password": "correct horse battery",
        }, headers=self.headers)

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
        response = self.client.get("/legacy")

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

    def test_legacy_endpoints_require_recruiter_authentication(self):
        client = self.test_app.test_client()
        csrf = client.get("/api/auth/csrf").get_json()["data"]["csrf_token"]
        headers = {"X-CSRFToken": csrf}
        for path, payload in (("/chat", {}), ("/generate_question", {}),
                              ("/ask-question", {}), ("/upload_resume", {})):
            response = client.post(path, json=payload, headers=headers)
            self.assertEqual(response.status_code, 401, path)

    def test_rate_limited_authentication_endpoint(self):
        responses = [self.client.post("/api/auth/login", json={
            "email": "legacy@example.com", "password": "incorrect password",
        }, headers=self.headers) for _ in range(11)]
        self.assertTrue(any(response.status_code == 429 for response in responses))

    def test_registration_endpoint_is_rate_limited(self):
        responses = [self.client.post("/api/auth/register", json={
            "name": f"Recruiter {index}", "email": f"r{index}@example.com",
            "password": "long enough password",
        }, headers=self.headers) for index in range(6)]
        self.assertTrue(any(response.status_code == 429 for response in responses))

    def test_legacy_ai_endpoints_are_rate_limited_after_authentication(self):
        responses = [self.client.post("/generate_question", json={}, headers=self.headers)
                     for _ in range(11)]
        self.assertTrue(any(response.status_code == 429 for response in responses))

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
