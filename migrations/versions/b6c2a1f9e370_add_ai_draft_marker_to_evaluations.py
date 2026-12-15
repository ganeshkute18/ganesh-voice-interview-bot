"""Mark generated evaluations as recruiter-review drafts.

Revision ID: b6c2a1f9e370
Revises: d4f59bc621a7
Create Date: 2026-12-15
"""
from alembic import op
import sqlalchemy as sa


revision = "b6c2a1f9e370"
down_revision = "d4f59bc621a7"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("interviews") as batch:
        batch.add_column(sa.Column("ai_request_count", sa.Integer(), nullable=False, server_default="0"))
        batch.alter_column("ai_request_count", server_default=None)
    with op.batch_alter_table("evaluations") as batch:
        batch.add_column(sa.Column("ai_draft", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch.alter_column("ai_draft", server_default=None)


def downgrade():
    op.drop_column("evaluations", "ai_draft")
    op.drop_column("interviews", "ai_request_count")
