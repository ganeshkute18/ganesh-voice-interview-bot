import tempfile
import unittest

from app import create_app
from extensions import db, limiter
from resume_parser import validate_resume_content
from routes.workspace import csv_safe


class PhaseNineSecurityTests(unittest.TestCase):
    def setUp(self):
        limiter.reset()
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app({
            "TESTING": True,
            "SECRET_KEY": "phase-nine-security-tests",
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{self.temp.name.replace(chr(92), '/')}/phase9.db",
            "WTF_CSRF_ENABLED": True,
        })
        with self.app.app_context():
            db.create_all()
        self.client = self.app.test_client()

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()
            db.engine.dispose()
        self.temp.cleanup()

    def headers(self):
        csrf = self.client.get("/api/auth/csrf").get_json()["data"]["csrf_token"]
        return {"X-CSRFToken": csrf}

    def register(self, email="security@example.test"):
        return self.client.post("/api/auth/register", json={
            "name": "Security Recruiter",
            "email": email,
            "password": "a sufficiently long password",
        }, headers=self.headers())

    def test_security_headers_and_no_store_policy(self):
        response = self.client.get("/api/auth/csrf")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertEqual(response.headers["Referrer-Policy"], "no-referrer")
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertTrue(response.headers["X-Request-ID"])

    def test_registration_duplicate_is_generic_and_no_account_enumeration_detail(self):
        first = self.register()
        self.assertEqual(first.status_code, 201)
        duplicate = self.register()
        self.assertEqual(duplicate.status_code, 409)
        message = duplicate.get_json()["error"]["message"]
        self.assertNotIn("already exists", message.lower())
        self.assertIn("could not be created", message.lower())

    def test_csv_formula_prefixes_are_neutralized(self):
        for value in ("=SUM(1,1)", "+cmd", "-10+20", "@SUM(A1)", " \n=HYPERLINK(\"x\")"):
            neutralized = csv_safe(value)
            self.assertTrue(neutralized.startswith("'"), neutralized)
        self.assertEqual(csv_safe("Synthetic evidence"), "Synthetic evidence")

    def test_resume_upload_rejects_fake_pdf_and_fake_docx_content(self):
        self.register()
        response = self.client.post("/api/candidates/upload", data={
            "name": "Synthetic Candidate",
            "email": "synthetic@example.test",
            "file": (b"not a pdf", "resume.pdf"),
        }, content_type="multipart/form-data", headers=self.headers())
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/api/candidates/upload", data={
            "name": "Synthetic Candidate",
            "email": "fake-docx@example.test",
            "file": (b"PKnot-a-real-docx", "resume.docx"),
        }, content_type="multipart/form-data", headers=self.headers())
        self.assertEqual(response.status_code, 400)

    def test_resume_content_validation_rejects_wrong_magic_and_accepts_pdf_magic(self):
        with self.assertRaises(ValueError):
            validate_resume_content(b"<html><script>alert(1)</script></html>", "resume.pdf")
        with self.assertRaises(ValueError):
            validate_resume_content(b"plain text", "resume.docx")
        validate_resume_content(b"%PDF-1.7\n%%EOF", "resume.pdf")


if __name__ == "__main__":
    unittest.main()
