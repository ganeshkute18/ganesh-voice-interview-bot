import io
import unittest
from unittest.mock import patch

import app


class InterviewRequestTests(unittest.TestCase):
    def setUp(self):
        app.app.config.update(TESTING=True)
        self.client = app.app.test_client()

    def test_chat_requires_request_scoped_context(self):
        response = self.client.post("/chat", json={"message": "Hello"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("resume", response.get_json()["error"].lower())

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
            response = self.client.post("/chat", json=payload)

        self.assertEqual(response.status_code, 200)
        prompt = captured["messages"][0]["content"]
        self.assertIn("Candidate A", prompt)
        self.assertIn("Backend Engineer", prompt)

    def test_resume_upload_rejects_unsupported_extension(self):
        response = self.client.post(
            "/upload_resume",
            data={"file": (io.BytesIO(b"not a resume"), "resume.txt")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)

    def test_oversized_request_has_json_error(self):
        response = self.client.post(
            "/upload_resume",
            data={"file": (io.BytesIO(b"x" * (10 * 1024 * 1024 + 1)), "resume.pdf")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 413)
        self.assertIn("10 MB", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
