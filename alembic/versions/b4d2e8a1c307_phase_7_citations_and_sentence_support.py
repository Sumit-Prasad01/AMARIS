"""phase 7 citations and summary sentence support

Revision ID: b4d2e8a1c307
Revises: 99ae56d23a49
Create Date: 2026-12-18 20:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b4d2e8a1c307"
down_revision: Union[str, Sequence[str], None] = "99ae56d23a49"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add JSON provenance columns for QA sources and summary sentence support."""
    op.add_column("messages", sa.Column("sources", sa.JSON(), nullable=True))
    op.add_column(
        "paper_analyses",
        sa.Column("summary_sentence_support", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    """Drop Phase 7 provenance columns."""
    op.drop_column("paper_analyses", "summary_sentence_support")
    op.drop_column("messages", "sources")
