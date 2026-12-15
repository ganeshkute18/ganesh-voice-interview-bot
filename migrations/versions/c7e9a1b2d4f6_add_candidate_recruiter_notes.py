"""Add private recruiter notes to candidates.

Revision ID: c7e9a1b2d4f6
Revises: b6c2a1f9e370
Create Date: 2026-12-15
"""
from alembic import op
import sqlalchemy as sa


revision = "c7e9a1b2d4f6"
down_revision = "b6c2a1f9e370"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("candidates") as batch:
        batch.add_column(sa.Column("recruiter_notes", sa.Text(), nullable=False, server_default=""))
        batch.alter_column("recruiter_notes", server_default=None)


def downgrade():
    with op.batch_alter_table("candidates") as batch:
        batch.drop_column("recruiter_notes")
