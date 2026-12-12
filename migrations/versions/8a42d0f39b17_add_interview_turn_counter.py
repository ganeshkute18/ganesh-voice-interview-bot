"""Add an atomic per-interview turn counter.

Revision ID: 8a42d0f39b17
Revises: cea117941e08
Create Date: 2026-12-13
"""
from alembic import op
import sqlalchemy as sa


revision = "8a42d0f39b17"
down_revision = "cea117941e08"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("interviews", sa.Column("turn_sequence", sa.Integer(), nullable=False, server_default="0"))
    op.execute(
        "UPDATE interviews SET turn_sequence = "
        "(SELECT COALESCE(MAX(sequence_number), 0) FROM interview_turns "
        "WHERE interview_turns.interview_id = interviews.id)"
    )
    with op.batch_alter_table("interviews") as batch_op:
        batch_op.alter_column("turn_sequence", server_default=None)


def downgrade():
    op.drop_column("interviews", "turn_sequence")
