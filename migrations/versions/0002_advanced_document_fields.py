"""Add category, ocr_used, table_count to documents and multi-doc fields to conversations.

Revision ID: 0002_advanced_fields
Revises: 0001_initial
Create Date: 2026-12-13
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_advanced_fields"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("category", sa.String(length=64), nullable=True))
    op.add_column(
        "documents",
        sa.Column("ocr_used", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "documents",
        sa.Column("table_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "conversations",
        sa.Column("mode", sa.String(length=32), nullable=False, server_default="single"),
    )
    op.add_column(
        "conversations",
        sa.Column("document_ids_json", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("conversations", "document_ids_json")
    op.drop_column("conversations", "mode")
    op.drop_column("documents", "table_count")
    op.drop_column("documents", "ocr_used")
    op.drop_column("documents", "category")
