import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from docx import Document

from app import create_app
from extensions import db
from models import Interview, InterviewTurn, User


class PhaseTwoApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.test_app = create_app({
            "TESTING": True,
            "SECRET_KEY": "phase-two-test-secret",
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{self.temp.name.replace(chr(92), '/')}/phase2.db",
            "WTF_CSRF_ENABLED": True,
            "PRIVATE_UPLOAD_DIR": self.temp.name,
        })
        with self.test_app.app_context():
            db.create_all()
        self.client, self.csrf = self.new_client()
        response = self.client.post("/api/auth/register", json={
            "name": "Recruiter One", "email": "one@example.com", "password": "correct horse battery",
        }, headers=self.headers(self.csrf))
        self.assertEqual(response.status_code, 201)

    def tearDown(self):
        with self.test_app.app_context():
            db.session.remove()
            db.drop_all()
            db.engine.dispose()
        self.temp.cleanup()

    def new_client(self):
        client = self.test_app.test_client()
        response = client.get("/api/auth/csrf")
        return client, response.get_json()["data"]["csrf_token"]

    @staticmethod
    def headers(token):
        return {"X-CSRFToken": token}

    @staticmethod
    def invitation_headers(token):
        return {"Authorization": f"Bearer {token}"}

    def make_recruiter(self, name, email):
        client, token = self.new_client()
        response = client.post("/api/auth/register", json={
            "name": name, "email": email, "password": "long enough password",
        }, headers=self.headers(token))
        self.assertEqual(response.status_code, 201)
        return client, token

    def create_job(self, client=None, token=None, title="Platform Engineer"):
        client = client or self.client
        token = token or self.csrf
        response = client.post("/api/jobs", json={
            "title": title, "department": "Engineering", "description": "Build APIs",
            "required_skills": ["Python"], "preferred_skills": ["PostgreSQL"],
            "experience_required": "3+ years", "interview_duration": 45,
        }, headers=self.headers(token))
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return response.get_json()["data"]

    def create_candidate(self, name="Casey Candidate", email="casey@example.com"):
        phone = "555-0100" if email == "casey@example.com" else "555-0200"
        if email != "casey@example.com":
            name = f"Candidate {email.split('@')[0]}"
        response = self.client.post("/api/candidates", json={
            "name": name, "email": email, "phone": phone, "experience": "4 years",
            "education": ["BSc"], "skills": ["Python"],
        }, headers=self.headers(self.csrf))
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return response.get_json()["data"]

    def create_application_and_invitation(self, email="casey@example.com"):
        job = self.create_job()
        candidate = self.create_candidate(email=email)
        response = self.client.post(f"/api/candidates/{candidate['id']}/applications",
                                    json={"job_id": job["id"]}, headers=self.headers(self.csrf))
        self.assertEqual(response.status_code, 201)
        application_id = response.get_json()["data"]["id"]
        invited = self.client.post("/api/interviews", json={"application_id": application_id},
                                   headers=self.headers(self.csrf))
        self.assertEqual(invited.status_code, 201, invited.get_data(as_text=True))
        return invited.get_json()["data"]

    def test_registration_login_and_password_hashing(self):
        with self.test_app.app_context():
            user = User.query.filter_by(email="one@example.com").one()
            self.assertNotEqual(user.password_hash, "correct horse battery")
            self.assertTrue(user.check_password("correct horse battery"))
        self.client.post("/api/auth/logout", headers=self.headers(self.csrf))
        self.csrf = self.client.get("/api/auth/csrf").get_json()["data"]["csrf_token"]
        response = self.client.post("/api/auth/login", json={
            "email": "one@example.com", "password": "correct horse battery",
        }, headers=self.headers(self.csrf))
        self.assertEqual(response.status_code, 200)
        bad = self.client.post("/api/auth/login", json={"email": "one@example.com", "password": "wrong"},
                               headers=self.headers(self.csrf))
        self.assertEqual(bad.status_code, 401)

    def test_csrf_and_authentication_are_required(self):
        unauthenticated, token = self.new_client()
        self.assertEqual(unauthenticated.get("/api/jobs").status_code, 401)
        no_csrf = unauthenticated.post("/api/jobs", json={}, headers={})
        self.assertEqual(no_csrf.status_code, 400)
        with_csrf = unauthenticated.post("/api/jobs", json={}, headers=self.headers(token))
        self.assertEqual(with_csrf.status_code, 401)

    def test_job_crud_and_lifecycle(self):
        job = self.create_job()
        job_id = job["id"]
        updated = self.client.patch(f"/api/jobs/{job_id}", json={"title": "Senior Platform Engineer"},
                                    headers=self.headers(self.csrf))
        self.assertEqual(updated.get_json()["data"]["title"], "Senior Platform Engineer")
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/activate", headers=self.headers(self.csrf)).get_json()["data"]["status"], "active")
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/close", headers=self.headers(self.csrf)).get_json()["data"]["status"], "closed")
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/jobs/{job_id}", headers=self.headers(self.csrf)).status_code, 200)

    def test_recruiter_ownership_is_enforced(self):
        job = self.create_job()
        candidate = self.create_candidate()
        other, other_csrf = self.make_recruiter("Recruiter Two", "two@example.com")
        self.assertEqual(other.get(f"/api/jobs/{job['id']}").status_code, 404)
        self.assertEqual(other.get(f"/api/candidates/{candidate['id']}").status_code, 404)
        self.assertEqual(other.patch(f"/api/jobs/{job['id']}", json={"title": "Stolen"},
                                     headers=self.headers(other_csrf)).status_code, 404)

    def test_candidate_create_duplicate_search_filter_and_update(self):
        job = self.create_job()
        candidate = self.create_candidate()
        duplicate = self.client.post("/api/candidates", json={"name": "Duplicate", "email": "casey@example.com"},
                                     headers=self.headers(self.csrf))
        self.assertEqual(duplicate.status_code, 409)
        self.client.post("/api/candidates", json={"name": "No Email", "phone": "555-0133"},
                         headers=self.headers(self.csrf))
        duplicate_without_email = self.client.post("/api/candidates", json={"name": "No Email", "phone": "555-0133"},
                                                   headers=self.headers(self.csrf))
        self.assertEqual(duplicate_without_email.status_code, 409)
        association = self.client.post(f"/api/candidates/{candidate['id']}/applications",
                                       json={"job_id": job["id"], "application_status": "reviewing"},
                                       headers=self.headers(self.csrf))
        self.assertEqual(association.status_code, 201)
        results = self.client.get(f"/api/candidates?q=Casey&job_id={job['id']}&status=reviewing")
        self.assertEqual(len(results.get_json()["data"]), 1)
        updated = self.client.patch(f"/api/candidates/{candidate['id']}", json={"phone": "555-0199"},
                                    headers=self.headers(self.csrf))
        self.assertEqual(updated.get_json()["data"]["phone"], "555-0199")

    def test_resume_upload_validation_and_private_download(self):
        invalid = self.client.post("/api/candidates/upload", data={
            "name": "Upload Candidate", "file": (io.BytesIO(b"x"), "resume.exe"),
        }, content_type="multipart/form-data", headers=self.headers(self.csrf))
        self.assertEqual(invalid.status_code, 400)
        doc = Document()
        doc.add_paragraph("Candidate has Python and database experience.")
        stream = io.BytesIO()
        doc.save(stream)
        uploaded = self.client.post("/api/candidates/upload", data={
            "name": "Upload Candidate", "email": "upload@example.com",
            "job_id": str(self.create_job()["id"]),
            "file": (io.BytesIO(stream.getvalue()), "candidate.docx"),
        }, content_type="multipart/form-data", headers=self.headers(self.csrf))
        self.assertEqual(uploaded.status_code, 201, uploaded.get_data(as_text=True))
        candidate_id = uploaded.get_json()["data"]["id"]
        self.assertIn("Python", uploaded.get_json()["data"]["resume_text"])
        self.assertEqual(self.client.get(f"/api/candidates/{candidate_id}/resume").status_code, 200)

    def test_invitation_token_is_hashed_expires_and_isolated(self):
        invitation = self.create_application_and_invitation()
        token = invitation["invitation_token"]
        with self.test_app.app_context():
            stored = db.session.get(Interview, invitation["id"])
            self.assertNotEqual(stored.invitation_token_hash, token)
            self.assertEqual(len(stored.invitation_token_hash), 64)
        candidate_client, _ = self.new_client()
        self.assertEqual(candidate_client.get(f"/candidate-api/interviews/{invitation['id']}",
                                              headers=self.invitation_headers("not-the-token")).status_code, 404)
        self.assertEqual(candidate_client.get(f"/candidate-api/interviews/{invitation['id']}",
                                              headers=self.invitation_headers(token)).status_code, 200)
        self.assertEqual(candidate_client.get(f"/candidate-api/interviews/{invitation['id'] + 999}",
                                              headers=self.invitation_headers(token)).status_code, 404)
        started = candidate_client.post(f"/candidate-api/interviews/{invitation['id']}/start", json={},
                                        headers=self.invitation_headers(token))
        self.assertEqual(started.status_code, 200)
        response = candidate_client.post(f"/candidate-api/interviews/{invitation['id']}/responses",
                                         json={"message": "I built APIs."}, headers=self.invitation_headers(token))
        self.assertEqual(response.status_code, 201)
        state = candidate_client.get(f"/candidate-api/interviews/{invitation['id']}",
                                     headers=self.invitation_headers(token)).get_json()["data"]
        self.assertEqual([turn["speaker"] for turn in state["turns"]], ["candidate"])
        self.assertEqual(candidate_client.post(f"/candidate-api/interviews/{invitation['id']}/complete", json={},
                                               headers=self.invitation_headers(token)).status_code, 200)
        with self.test_app.app_context():
            stored = db.session.get(Interview, invitation["id"])
            stored.invitation_expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
            db.session.commit()
        self.assertEqual(candidate_client.get(f"/candidate-api/interviews/{invitation['id']}",
                                              headers=self.invitation_headers(token)).status_code, 410)

    def test_interview_recruiter_ownership_and_concurrent_session_isolation(self):
        first = self.create_application_and_invitation()
        second = self.create_application_and_invitation(email="second@example.com")
        first_token, second_token = first["invitation_token"], second["invitation_token"]
        def answer(token, text):
            client = self.test_app.test_client()
            interview_id = first["id"] if token == first_token else second["id"]
            headers = self.invitation_headers(token)
            started = client.post(f"/candidate-api/interviews/{interview_id}/start", json={}, headers=headers)
            submitted = client.post(f"/candidate-api/interviews/{interview_id}/responses",
                                    json={"message": text}, headers=headers)
            return started.status_code, submitted.status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            first_result = pool.submit(answer, first_token, "First answer")
            second_result = pool.submit(answer, second_token, "Second answer")
            self.assertEqual(first_result.result(), (200, 201))
            self.assertEqual(second_result.result(), (200, 201))
        first_state = self.client.get(f"/candidate-api/interviews/{first['id']}",
                                      headers=self.invitation_headers(first_token)).get_json()["data"]
        second_state = self.client.get(f"/candidate-api/interviews/{second['id']}",
                                       headers=self.invitation_headers(second_token)).get_json()["data"]
        self.assertEqual(first_state["turns"][0]["message"], "First answer")
        self.assertEqual(second_state["turns"][0]["message"], "Second answer")
        other, other_csrf = self.make_recruiter("Recruiter Two", "two@example.com")
        self.assertEqual(other.get(f"/api/interviews/{first['id']}").status_code, 404)

    def test_interview_turns_evaluations_and_persistence(self):
        invitation = self.create_application_and_invitation()
        turn = self.client.post(f"/api/interviews/{invitation['id']}/turns", json={"message": "Tell me about your work."},
                                headers=self.headers(self.csrf))
        self.assertEqual(turn.status_code, 201)
        saved = self.client.put(f"/api/evaluations/{invitation['id']}", json={
            "criterion_scores": {"technical": {"score": 4, "evidence": "Explained API design."}},
            "strengths": ["Clear examples"], "improvement_areas": ["Verify deployment detail"],
            "summary": "Evidence-backed human review.",
        }, headers=self.headers(self.csrf))
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(self.client.get(f"/api/evaluations/{invitation['id']}").status_code, 200)
        with self.test_app.app_context():
            db.session.remove()
            self.assertEqual(InterviewTurn.query.filter_by(interview_id=invitation["id"]).count(), 1)
            self.assertEqual(db.session.get(Interview, invitation["id"]).evaluation.summary, "Evidence-backed human review.")

    def test_migration_upgrade_creates_schema(self):
        with self.test_app.app_context():
            db.drop_all()
        result = self.test_app.test_cli_runner().invoke(args=["db", "upgrade"])
        self.assertEqual(result.exit_code, 0, result.output)
        with self.test_app.app_context():
            self.assertTrue(db.session.get_bind().dialect.has_table(db.session.connection(), "interviews"))
            self.assertTrue(db.session.get_bind().dialect.has_table(db.session.connection(), "alembic_version"))


if __name__ == "__main__":
    unittest.main()
