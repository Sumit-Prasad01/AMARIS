"""phase 9 paper tables and references_raw

Revision ID: c7a1f3e9b204
Revises: b4d2e8a1c307
Create Date: 2026-12-19 22:15:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c7a1f3e9b204"
down_revision: Union[str, Sequence[str], None] = "b4d2e8a1c307"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add PaperAnalysis.references_raw and paper_tables table."""
    op.add_column("paper_analyses", sa.Column("references_raw", sa.Text(), nullable=True))
    op.create_table(
        "paper_tables",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("paper_id", sa.UUID(), nullable=False),
        sa.Column("chat_id", sa.UUID(), nullable=False),
        sa.Column("page", sa.Integer(), nullable=False),
        sa.Column("caption", sa.String(length=500), nullable=True),
        sa.Column("rows", sa.JSON(), nullable=True),
        sa.Column("markdown", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True
        ),
        sa.ForeignKeyConstraint(["paper_id"], ["paper_analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_paper_table_paper", "paper_tables", ["paper_id"], unique=False)
    op.create_index("ix_paper_table_chat", "paper_tables", ["chat_id"], unique=False)


def downgrade() -> None:
    """Drop paper_tables table and PaperAnalysis.references_raw."""
    op.drop_index("ix_paper_table_chat", table_name="paper_tables")
    op.drop_index("ix_paper_table_paper", table_name="paper_tables")
    op.drop_table("paper_tables")
    op.drop_column("paper_analyses", "references_raw")
