import io
import os
import re
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from docx import Document

from app import create_app
from extensions import db, limiter
from models import Interview


class PhaseThreeIntegrationTests(unittest.TestCase):
    def setUp(self):
        limiter.reset()
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app({
            "TESTING": True,
            "SECRET_KEY": "phase-three-integration-secret",
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{self.temp.name.replace(chr(92), '/')}/integration.db",
            "WTF_CSRF_ENABLED": True,
            "PRIVATE_UPLOAD_DIR": os.path.join(self.temp.name, "private"),
            "INTERVIEW_AI_ENABLED": False,
        })
        with self.app.app_context():
            db.create_all()
        self.client = self.app.test_client()
        self.csrf = self.csrf_for(self.client)
        self.headers = {"X-CSRFToken": self.csrf}

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()
            db.engine.dispose()
        self.temp.cleanup()

    @staticmethod
    def csrf_for(client):
        return client.get("/api/auth/csrf").get_json()["data"]["csrf_token"]

    @staticmethod
    def bearer(token):
        return {"Authorization": f"Bearer {token}"}

    def register(self, client=None, email="owner@example.com"):
        client = client or self.client
        csrf = self.csrf_for(client)
        response = client.post("/api/auth/register", json={
            "name": "Workspace Recruiter", "email": email, "password": "a sufficiently long password",
        }, headers={"X-CSRFToken": csrf})
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return csrf

    def create_job(self):
        response = self.client.post("/api/jobs", json={
            "title": "Platform Engineer", "department": "Engineering", "description": "Build secure services.",
            "required_skills": ["Python"], "preferred_skills": ["PostgreSQL"], "interview_duration": 30,
        }, headers=self.headers)
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return response.get_json()["data"]

    def upload_resume(self, name="Candidate One", email="candidate@example.com"):
        document = Document()
        document.add_paragraph("Candidate has Python and database experience.")
        stream = io.BytesIO()
        document.save(stream)
        response = self.client.post("/api/candidates/upload", data={
            "name": name,
            "email": email,
            "file": (io.BytesIO(stream.getvalue()), "candidate.docx"),
        }, content_type="multipart/form-data", headers=self.headers)
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return response.get_json()["data"]

    def create_invitation(self, scheduled_at=None, expires_in_hours=168, email="candidate@example.com"):
        job = self.create_job()
        candidate = self.upload_resume(email=email)
        association = self.client.post(f"/api/candidates/{candidate['id']}/applications", json={
            "job_id": job["id"], "application_status": "reviewing",
        }, headers=self.headers)
        self.assertEqual(association.status_code, 201, association.get_data(as_text=True))
        payload = {"application_id": association.get_json()["data"]["id"], "expires_in_hours": expires_in_hours}
        if scheduled_at:
            payload["scheduled_at"] = scheduled_at
        response = self.client.post("/api/interviews", json=payload, headers=self.headers)
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return candidate, response.get_json()["data"]

    def test_flask_serves_react_assets_spa_refresh_and_keeps_api_namespaces_isolated(self):
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn(b"/assets/", root.data)
        root.close()
        nested = self.client.get("/jobs")
        self.assertEqual(nested.status_code, 200)
        nested.close()
        index = root.get_data(as_text=True)
        asset_paths = re.findall(r'(?:src|href)="([^"]*/assets/[^"]+)"', index)
        self.assertTrue(asset_paths, "built index should reference versioned frontend assets")
        for path in asset_paths:
            asset = self.client.get(path)
            self.assertEqual(asset.status_code, 200, path)
            self.assertTrue(asset.mimetype in {"text/javascript", "text/css"}, asset.mimetype)
            if asset.mimetype == "text/javascript":
                self.assertNotIn(b"candidate@example.com", asset.data)
                self.assertNotIn(b"GROQ_API_KEY", asset.data)
            asset.close()
        for path in ("/api/not-a-real-endpoint", "/candidate-api/not-a-real-endpoint"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.get_json()["ok"], False)

    def test_recruiter_registration_login_logout_and_csrf(self):
        self.assertEqual(self.client.post("/api/auth/register", json={
            "name": "No CSRF", "email": "csrf@example.com", "password": "a sufficiently long password",
        }).status_code, 400)
        self.register()
        self.assertEqual(self.client.get("/api/auth/me").status_code, 200)
        logout_csrf = self.csrf_for(self.client)
        self.assertEqual(self.client.post("/api/auth/logout", headers={"X-CSRFToken": logout_csrf}).status_code, 200)
        self.assertEqual(self.client.get("/api/jobs").status_code, 401)
        login_csrf = self.csrf_for(self.client)
        login = self.client.post("/api/auth/login", json={
            "email": "owner@example.com", "password": "a sufficiently long password",
        }, headers={"X-CSRFToken": login_csrf})
        self.assertEqual(login.status_code, 200)
        self.assertEqual(self.client.get("/api/jobs").status_code, 200)

    def test_job_upload_association_invitation_completion_and_evaluation_flow(self):
        self.register()
        job = self.create_job()
        candidate = self.upload_resume()
        self.assertIn("Python", candidate["resume_text"])
        associate = self.client.post(f"/api/candidates/{candidate['id']}/applications", json={
            "job_id": job["id"], "application_status": "new",
        }, headers=self.headers)
        self.assertEqual(associate.status_code, 201)
        application_id = associate.get_json()["data"]["id"]
        invited = self.client.post("/api/interviews", json={"application_id": application_id}, headers=self.headers)
        self.assertEqual(invited.status_code, 201)
        interview = invited.get_json()["data"]
        token = interview["invitation_token"]
        candidate_headers = self.bearer(token)

        initial = self.client.get(f"/candidate-api/interviews/{interview['id']}", headers=candidate_headers)
        self.assertEqual(initial.status_code, 200)
        self.assertEqual(self.client.get(f"/api/candidates/{candidate['id']}/resume").status_code, 200)
        other = self.app.test_client()
        self.register(other, "other@example.com")
        self.assertEqual(other.get(f"/api/candidates/{candidate['id']}/resume").status_code, 404)

        self.assertEqual(self.client.post(f"/candidate-api/interviews/{interview['id']}/start", json={}, headers=candidate_headers).status_code, 200)
        self.assertEqual(self.client.post(f"/candidate-api/interviews/{interview['id']}/responses", json={"message": "I built secure APIs."}, headers=candidate_headers).status_code, 201)
        completed = self.client.post(f"/candidate-api/interviews/{interview['id']}/complete", json={}, headers=candidate_headers)
        self.assertEqual(completed.status_code, 200)
        self.assertEqual(self.client.post(f"/candidate-api/interviews/{interview['id']}/responses", json={"message": "late"}, headers=candidate_headers).status_code, 409)

        evaluation_payload = {"criterion_scores": {"technical": 4}, "strengths": ["Clear reasoning"],
                              "improvement_areas": ["More detail"], "summary": "Strong discussion."}
        saved = self.client.put(f"/api/evaluations/{interview['id']}", json=evaluation_payload, headers=self.headers)
        self.assertEqual(saved.status_code, 200)
        evaluation_payload["summary"] = "Updated recruiter notes."
        edited = self.client.put(f"/api/evaluations/{interview['id']}", json=evaluation_payload, headers=self.headers)
        self.assertEqual(edited.get_json()["data"]["summary"], "Updated recruiter notes.")

    def test_future_scheduled_invitation_cannot_start_early_then_can_start(self):
        self.register()
        start_time = datetime.now(timezone.utc) + timedelta(hours=1)
        _, interview = self.create_invitation(scheduled_at=start_time.isoformat())
        headers = self.bearer(interview["invitation_token"])
        early = self.client.post(f"/candidate-api/interviews/{interview['id']}/start", json={}, headers=headers)
        self.assertEqual(early.status_code, 409)
        self.assertIn("scheduled time", early.get_json()["error"]["message"])
        with self.app.app_context():
            record = db.session.get(Interview, interview["id"])
            record.scheduled_at = datetime.now(timezone.utc) - timedelta(minutes=1)
            db.session.commit()
        available = self.client.post(f"/candidate-api/interviews/{interview['id']}/start", json={}, headers=headers)
        self.assertEqual(available.status_code, 200)

    def test_expiration_and_revocation_block_candidate_access(self):
        self.register()
        _, expired = self.create_invitation(expires_in_hours=1)
        with self.app.app_context():
            record = db.session.get(Interview, expired["id"])
            record.invitation_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
            db.session.commit()
        response = self.client.get(f"/candidate-api/interviews/{expired['id']}", headers=self.bearer(expired["invitation_token"]))
        self.assertEqual(response.status_code, 410)

        _, revoked = self.create_invitation(email="revoked@example.com")
        revoke = self.client.post(f"/api/interviews/{revoked['id']}/revoke", json={}, headers=self.headers)
        self.assertEqual(revoke.status_code, 200)
        blocked = self.client.get(f"/candidate-api/interviews/{revoked['id']}", headers=self.bearer(revoked["invitation_token"]))
        self.assertEqual(blocked.status_code, 410)


if __name__ == "__main__":
    unittest.main()
