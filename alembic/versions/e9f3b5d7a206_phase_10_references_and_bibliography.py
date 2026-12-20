"""phase 10 paper references table and bibliography column

Revision ID: e9f3b5d7a206
Revises: d8e2a4c6f105
Create Date: 2026-12-20 18:22:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "e9f3b5d7a206"
down_revision: Union[str, Sequence[str], None] = "d8e2a4c6f105"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create paper_references table and add bibliography JSON to literature_reviews."""
    op.create_table(
        "paper_references",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("paper_id", sa.UUID(), nullable=False),
        sa.Column("chat_id", sa.UUID(), nullable=False),
        sa.Column("ref_index", sa.Integer(), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=True),
        sa.Column("title", sa.String(length=500), nullable=True),
        sa.Column("authors", sa.JSON(), nullable=True),
        sa.Column("year", sa.Integer(), nullable=True),
        sa.Column("doi", sa.String(length=200), nullable=True),
        sa.Column("arxiv_id", sa.String(length=80), nullable=True),
        sa.Column("venue", sa.String(length=300), nullable=True),
        sa.Column("url", sa.String(length=1000), nullable=True),
        sa.Column("external_id", sa.String(length=200), nullable=True),
        sa.Column("resolved", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("resolved_source", sa.String(length=50), nullable=True),
        sa.Column("citation_count", sa.Integer(), nullable=True),
        sa.Column("linked_paper_id", sa.UUID(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True
        ),
        sa.ForeignKeyConstraint(["paper_id"], ["paper_analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_paper_ref_paper", "paper_references", ["paper_id"], unique=False)
    op.create_index("ix_paper_ref_chat", "paper_references", ["chat_id"], unique=False)
    op.create_index("ix_paper_ref_doi", "paper_references", ["doi"], unique=False)
    op.create_index(
        "ix_paper_ref_linked_paper", "paper_references", ["linked_paper_id"], unique=False
    )
    op.add_column("literature_reviews", sa.Column("bibliography", sa.JSON(), nullable=True))


def downgrade() -> None:
    """Drop bibliography column and paper_references table."""
    op.drop_column("literature_reviews", "bibliography")
    op.drop_index("ix_paper_ref_linked_paper", table_name="paper_references")
    op.drop_index("ix_paper_ref_doi", table_name="paper_references")
    op.drop_index("ix_paper_ref_chat", table_name="paper_references")
    op.drop_index("ix_paper_ref_paper", table_name="paper_references")
    op.drop_table("paper_references")
