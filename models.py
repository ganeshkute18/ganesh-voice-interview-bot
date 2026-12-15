from datetime import datetime, timezone

from flask_login import UserMixin
from sqlalchemy import CheckConstraint, UniqueConstraint, Index
from werkzeug.security import check_password_hash, generate_password_hash

from extensions import db


def utcnow():
    return datetime.now(timezone.utc)


class User(UserMixin, db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(254), nullable=False, unique=True, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(24), nullable=False, default="recruiter")
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    jobs = db.relationship("Job", back_populates="recruiter", cascade="all, delete-orphan")
    candidates = db.relationship("Candidate", back_populates="recruiter", cascade="all, delete-orphan")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Job(db.Model):
    __tablename__ = "jobs"
    __table_args__ = (CheckConstraint("status in ('draft','active','closed')", name="ck_job_status"),)
    id = db.Column(db.Integer, primary_key=True)
    recruiter_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title = db.Column(db.String(180), nullable=False)
    department = db.Column(db.String(120), nullable=True)
    description = db.Column(db.Text, nullable=False)
    required_skills = db.Column(db.JSON, nullable=False, default=list)
    preferred_skills = db.Column(db.JSON, nullable=False, default=list)
    experience_required = db.Column(db.String(120), nullable=True)
    interview_duration = db.Column(db.Integer, nullable=False, default=30)
    status = db.Column(db.String(24), nullable=False, default="draft", index=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    recruiter = db.relationship("User", back_populates="jobs")
    applications = db.relationship("Application", back_populates="job", cascade="all, delete-orphan")
    interviews = db.relationship("Interview", back_populates="job", cascade="all, delete-orphan")


class Candidate(db.Model):
    __tablename__ = "candidates"
    __table_args__ = (
        UniqueConstraint("recruiter_id", "email", name="uq_candidate_recruiter_email"),
        UniqueConstraint("recruiter_id", "name", "phone", name="uq_candidate_recruiter_name_phone"),
        Index("ix_candidate_recruiter_name", "recruiter_id", "name"),
    )
    id = db.Column(db.Integer, primary_key=True)
    recruiter_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name = db.Column(db.String(160), nullable=False)
    email = db.Column(db.String(254), nullable=True)
    phone = db.Column(db.String(40), nullable=True)
    experience = db.Column(db.String(120), nullable=True)
    education = db.Column(db.JSON, nullable=False, default=list)
    skills = db.Column(db.JSON, nullable=False, default=list)
    resume_text = db.Column(db.Text, nullable=True)
    resume_storage_key = db.Column(db.String(500), nullable=True)
    recruiter_notes = db.Column(db.Text, nullable=False, default="")
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    recruiter = db.relationship("User", back_populates="candidates")
    applications = db.relationship("Application", back_populates="candidate", cascade="all, delete-orphan")


class Application(db.Model):
    __tablename__ = "applications"
    __table_args__ = (
        UniqueConstraint("candidate_id", "job_id", name="uq_application_candidate_job"),
        CheckConstraint("application_status in ('new','reviewing','interview','shortlisted','rejected','hired')", name="ck_application_status"),
    )
    id = db.Column(db.Integer, primary_key=True)
    candidate_id = db.Column(db.Integer, db.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id = db.Column(db.Integer, db.ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    recruiter_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    application_status = db.Column(db.String(24), nullable=False, default="new", index=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    candidate = db.relationship("Candidate", back_populates="applications")
    job = db.relationship("Job", back_populates="applications")
    interviews = db.relationship("Interview", back_populates="application", cascade="all, delete-orphan")


class Interview(db.Model):
    __tablename__ = "interviews"
    __table_args__ = (CheckConstraint("status in ('invited','scheduled','in_progress','completed','cancelled','expired')", name="ck_interview_status"),)
    id = db.Column(db.Integer, primary_key=True)
    candidate_id = db.Column(db.Integer, db.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id = db.Column(db.Integer, db.ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    application_id = db.Column(db.Integer, db.ForeignKey("applications.id", ondelete="CASCADE"), nullable=False, index=True)
    invitation_token_hash = db.Column(db.String(64), nullable=False, unique=True, index=True)
    invitation_expires_at = db.Column(db.DateTime(timezone=True), nullable=False, index=True)
    invitation_revoked_at = db.Column(db.DateTime(timezone=True), nullable=True)
    invitation_use_count = db.Column(db.Integer, nullable=False, default=0)
    turn_sequence = db.Column(db.Integer, nullable=False, default=0)
    invitation_last_used_at = db.Column(db.DateTime(timezone=True), nullable=True)
    interview_plan = db.Column(db.JSON, nullable=True)
    current_stage = db.Column(db.String(32), nullable=False, default="not_started")
    current_competency = db.Column(db.String(80), nullable=True)
    current_objective = db.Column(db.String(500), nullable=True)
    primary_question_count = db.Column(db.Integer, nullable=False, default=0)
    current_followup_count = db.Column(db.Integer, nullable=False, default=0)
    total_question_count = db.Column(db.Integer, nullable=False, default=0)
    covered_competencies = db.Column(db.JSON, nullable=False, default=list)
    progress = db.Column(db.Float, nullable=False, default=0.0)
    ai_metadata = db.Column(db.JSON, nullable=False, default=dict)
    ai_request_count = db.Column(db.Integer, nullable=False, default=0)
    status = db.Column(db.String(24), nullable=False, default="invited", index=True)
    scheduled_at = db.Column(db.DateTime(timezone=True), nullable=True)
    started_at = db.Column(db.DateTime(timezone=True), nullable=True)
    completed_at = db.Column(db.DateTime(timezone=True), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    candidate = db.relationship("Candidate")
    job = db.relationship("Job", back_populates="interviews")
    application = db.relationship("Application", back_populates="interviews")
    turns = db.relationship("InterviewTurn", back_populates="interview", cascade="all, delete-orphan", order_by="InterviewTurn.sequence_number")
    evaluation = db.relationship("Evaluation", back_populates="interview", uselist=False, cascade="all, delete-orphan")


class InterviewTurn(db.Model):
    __tablename__ = "interview_turns"
    __table_args__ = (
        UniqueConstraint("interview_id", "sequence_number", name="uq_interview_turn_sequence"),
        UniqueConstraint("interview_id", "client_turn_id", name="uq_interview_turn_client_id"),
        CheckConstraint("speaker in ('interviewer','candidate','system')", name="ck_turn_speaker"),
    )
    id = db.Column(db.Integer, primary_key=True)
    interview_id = db.Column(db.Integer, db.ForeignKey("interviews.id", ondelete="CASCADE"), nullable=False, index=True)
    sequence_number = db.Column(db.Integer, nullable=False)
    speaker = db.Column(db.String(24), nullable=False)
    message = db.Column(db.Text, nullable=False)
    turn_metadata = db.Column(db.JSON, nullable=True)
    client_turn_id = db.Column(db.String(36), nullable=True)
    timestamp = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    interview = db.relationship("Interview", back_populates="turns")


class Evaluation(db.Model):
    __tablename__ = "evaluations"
    id = db.Column(db.Integer, primary_key=True)
    interview_id = db.Column(db.Integer, db.ForeignKey("interviews.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    criterion_scores = db.Column(db.JSON, nullable=False, default=dict)
    strengths = db.Column(db.JSON, nullable=False, default=list)
    improvement_areas = db.Column(db.JSON, nullable=False, default=list)
    summary = db.Column(db.Text, nullable=False, default="")
    ai_draft = db.Column(db.Boolean, nullable=False, default=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    interview = db.relationship("Interview", back_populates="evaluation")
