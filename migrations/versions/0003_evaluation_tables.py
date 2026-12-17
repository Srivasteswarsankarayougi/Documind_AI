"""Add evaluation_cases and evaluation_runs tables.

Revision ID: 0003_evaluation_tables
Revises: 0002_advanced_fields
Create Date: 2026-12-14
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003_evaluation_tables"
down_revision: Union[str, None] = "0002_advanced_fields"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "evaluation_cases",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "document_id",
            sa.Integer(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("expected_answer", sa.Text(), nullable=True),
        sa.Column("expected_pages_json", sa.Text(), nullable=False),
        sa.Column("expected_chunk_ids_json", sa.Text(), nullable=False),
        sa.Column("expected_keywords_json", sa.Text(), nullable=False),
        sa.Column("expected_evidence", sa.Text(), nullable=True),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("difficulty", sa.String(length=16), nullable=False),
        sa.Column("expected_answerable", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_evaluation_cases_id", "evaluation_cases", ["id"])
    op.create_index("ix_eval_cases_user_doc", "evaluation_cases", ["user_id", "document_id"])

    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "document_id",
            sa.Integer(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("top_k", sa.Integer(), nullable=False),
        sa.Column("use_hybrid", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("use_rerank", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("cases_result_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_evaluation_runs_id", "evaluation_runs", ["id"])
    op.create_index("ix_eval_runs_user_doc", "evaluation_runs", ["user_id", "document_id"])


def downgrade() -> None:
    op.drop_table("evaluation_runs")
    op.drop_table("evaluation_cases")
