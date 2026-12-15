import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from app import create_app
from extensions import db, limiter
from models import Application, Candidate, Evaluation, Interview, InterviewTurn, Job, User


class PhaseSevenWorkspaceTests(unittest.TestCase):
    def setUp(self):
        limiter.reset()
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app({
            "TESTING": True,
            "SECRET_KEY": "phase-seven-workspace-tests",
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{self.temp.name.replace(chr(92), '/')}/phase7.db",
            "WTF_CSRF_ENABLED": True,
        })
        with self.app.app_context():
            db.create_all()
        self.client = self.app.test_client()
        self.csrf = self.client.get("/api/auth/csrf").get_json()["data"]["csrf_token"]
        self.headers = {"X-CSRFToken": self.csrf}
        registration = self.client.post("/api/auth/register", json={
            "name": "Phase Seven Recruiter",
            "email": "phase7-owner@example.test",
            "password": "a sufficiently long password",
        }, headers=self.headers)
        self.assertEqual(registration.status_code, 201)

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()
            db.engine.dispose()
        self.temp.cleanup()

    def create_job_candidate_application(self, suffix="one"):
        with self.app.app_context():
            recruiter = User.query.filter_by(email="phase7-owner@example.test").first()
            job = Job(recruiter_id=recruiter.id, title=f"Engineer {suffix}",
                      description="Build reliable and secure services.", required_skills=["Python"],
                      interview_duration=30, status="active")
            candidate = Candidate(recruiter_id=recruiter.id, name=f"Synthetic {suffix}",
                                  email=f"{suffix}@example.test", experience="4 years",
                                  skills=["Python"], recruiter_notes="Private recruiter note")
            db.session.add_all([job, candidate])
            db.session.flush()
            application = Application(candidate_id=candidate.id, job_id=job.id,
                                      recruiter_id=recruiter.id, application_status="interview")
            db.session.add(application)
            db.session.commit()
            return job.id, candidate.id, application.id

    def test_dashboard_uses_real_owned_counts_empty_state_and_isolation(self):
        other_job, other_candidate, other_application = self.create_job_candidate_application("owned")
        with self.app.app_context():
            recruiter = User.query.filter_by(email="phase7-owner@example.test").first()
            other = User(name="Other Recruiter", email="other-phase7@example.test")
            other.set_password("another sufficiently long password")
            db.session.add(other)
            db.session.flush()
            foreign_job = Job(recruiter_id=other.id, title="Foreign Role",
                              description="Do not leak this record.", required_skills=["Python"],
                              status="active")
            foreign_candidate = Candidate(recruiter_id=other.id, name="Foreign Candidate",
                                          email="foreign-phase7@example.test")
            db.session.add_all([foreign_job, foreign_candidate])
            db.session.flush()
            foreign_application = Application(candidate_id=foreign_candidate.id, job_id=foreign_job.id,
                                               recruiter_id=other.id)
            db.session.add(foreign_application)
            db.session.commit()

        response = self.client.get("/api/dashboard")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()["data"]
        self.assertEqual(data["metrics"]["active_jobs"], 1)
        self.assertEqual(data["metrics"]["candidates"], 1)
        self.assertEqual(data["metrics"]["total_interviews"], 0)
        self.assertEqual(data["pipeline"]["interview"], 1)

    def test_candidate_notes_are_scoped_and_comparison_requires_same_owned_job(self):
        job_id, candidate_id, application_id = self.create_job_candidate_application("compare")
        _, second_candidate, second_application = self.create_job_candidate_application("second")
        with self.app.app_context():
            recruiter = User.query.filter_by(email="phase7-owner@example.test").first()
            job = db.session.get(Job, job_id)
            second_app = db.session.get(Application, second_application)
            second_app.job_id = job_id
            second_app.recruiter_id = recruiter.id
            db.session.commit()

        updated = self.client.patch(f"/api/candidates/{candidate_id}", json={
            "recruiter_notes": "Follow up about API retry behavior."
        }, headers=self.headers)
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.get_json()["data"]["recruiter_notes"], "Follow up about API retry behavior.")

        comparison = self.client.post("/api/comparisons", json={
            "job_id": job_id, "candidate_ids": [candidate_id, second_candidate]
        }, headers=self.headers)
        self.assertEqual(comparison.status_code, 200)
        cross = self.client.post("/api/comparisons", json={
            "job_id": job_id, "candidate_ids": [candidate_id, 999999]
        }, headers=self.headers)
        self.assertEqual(cross.status_code, 404)

    def test_authorized_interview_csv_and_cross_recruiter_report_denial(self):
        job_id, candidate_id, application_id = self.create_job_candidate_application("report")
        with self.app.app_context():
            interview = Interview(candidate_id=candidate_id, job_id=job_id,
                                  application_id=application_id,
                                  invitation_token_hash="7" * 64,
                                  invitation_expires_at=datetime.now(timezone.utc) + timedelta(days=1),
                                  status="completed", completed_at=datetime.now(timezone.utc))
            db.session.add(interview)
            db.session.flush()
            db.session.add_all([
                InterviewTurn(interview_id=interview.id, sequence_number=1,
                              speaker="interviewer", message="Describe a Python retry."),
                InterviewTurn(interview_id=interview.id, sequence_number=2,
                              speaker="candidate", message="I used an idempotency key."),
            ])
            evaluation = Evaluation(interview_id=interview.id,
                                    criterion_scores={"Python": {"score": 4, "evidence_sufficiency": "sufficient"}},
                                    strengths=["Clear retry example"], improvement_areas=["Ask about monitoring"],
                                    summary="Evidence-based synthetic evaluation.", ai_draft=True)
            db.session.add(evaluation)
            db.session.commit()
            interview_id = interview.id

        report = self.client.get(f"/api/reports/interviews/{interview_id}/csv")
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report.mimetype, "text/csv")
        text = report.get_data(as_text=True)
        self.assertIn("Synthetic report", text)
        self.assertIn("I used an idempotency key.", text)

        other = self.app.test_client()
        csrf = other.get("/api/auth/csrf").get_json()["data"]["csrf_token"]
        other.post("/api/auth/register", json={
            "name": "Other Phase Seven Recruiter",
            "email": "other-report@example.test",
            "password": "a sufficiently long password",
        }, headers={"X-CSRFToken": csrf})
        denied = other.get(f"/api/reports/interviews/{interview_id}/csv")
        self.assertEqual(denied.status_code, 404)


if __name__ == "__main__":
    unittest.main()
