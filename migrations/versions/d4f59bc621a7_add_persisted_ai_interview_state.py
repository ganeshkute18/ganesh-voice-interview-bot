"""Add persisted AI interview planning and progress state.

Revision ID: d4f59bc621a7
Revises: 8a42d0f39b17
Create Date: 2026-12-13
"""
from alembic import op
import sqlalchemy as sa


revision = "d4f59bc621a7"
down_revision = "8a42d0f39b17"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("interviews", sa.Column("interview_plan", sa.JSON(), nullable=True))
    op.add_column("interviews", sa.Column("current_stage", sa.String(length=32), server_default="not_started", nullable=False))
    op.add_column("interviews", sa.Column("current_competency", sa.String(length=80), nullable=True))
    op.add_column("interviews", sa.Column("current_objective", sa.String(length=500), nullable=True))
    op.add_column("interviews", sa.Column("primary_question_count", sa.Integer(), server_default="0", nullable=False))
    op.add_column("interviews", sa.Column("current_followup_count", sa.Integer(), server_default="0", nullable=False))
    op.add_column("interviews", sa.Column("total_question_count", sa.Integer(), server_default="0", nullable=False))
    op.add_column("interviews", sa.Column("covered_competencies", sa.JSON(), server_default=sa.text("'[]'"), nullable=False))
    op.add_column("interviews", sa.Column("progress", sa.Float(), server_default="0", nullable=False))
    op.add_column("interviews", sa.Column("ai_metadata", sa.JSON(), server_default=sa.text("'{}'"), nullable=False))
    op.add_column("interview_turns", sa.Column("turn_metadata", sa.JSON(), nullable=True))
    with op.batch_alter_table("interview_turns") as batch:
        batch.add_column(sa.Column("client_turn_id", sa.String(length=36), nullable=True))
        batch.create_unique_constraint("uq_interview_turn_client_id", ["interview_id", "client_turn_id"])


def downgrade():
    with op.batch_alter_table("interview_turns") as batch:
        batch.drop_constraint("uq_interview_turn_client_id", type_="unique")
        batch.drop_column("client_turn_id")
    op.drop_column("interview_turns", "turn_metadata")
    op.drop_column("interviews", "ai_metadata")
    op.drop_column("interviews", "progress")
    op.drop_column("interviews", "covered_competencies")
    op.drop_column("interviews", "total_question_count")
    op.drop_column("interviews", "current_followup_count")
    op.drop_column("interviews", "primary_question_count")
    op.drop_column("interviews", "current_objective")
    op.drop_column("interviews", "current_competency")
    op.drop_column("interviews", "current_stage")
    op.drop_column("interviews", "interview_plan")
