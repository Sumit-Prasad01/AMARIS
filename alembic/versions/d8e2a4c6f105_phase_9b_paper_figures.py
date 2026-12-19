"""phase 9b paper figures table

Revision ID: d8e2a4c6f105
Revises: c7a1f3e9b204
Create Date: 2026-12-19 22:25:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d8e2a4c6f105"
down_revision: Union[str, Sequence[str], None] = "c7a1f3e9b204"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create paper_figures table for extracted PDF images and captions."""
    op.create_table(
        "paper_figures",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("paper_id", sa.UUID(), nullable=False),
        sa.Column("chat_id", sa.UUID(), nullable=False),
        sa.Column("page", sa.Integer(), nullable=False),
        sa.Column("caption", sa.String(length=500), nullable=True),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("image_path", sa.String(length=1000), nullable=True),
        sa.Column("ocr_text", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True
        ),
        sa.ForeignKeyConstraint(["paper_id"], ["paper_analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_paper_figure_paper", "paper_figures", ["paper_id"], unique=False)
    op.create_index("ix_paper_figure_chat", "paper_figures", ["chat_id"], unique=False)


def downgrade() -> None:
    """Drop paper_figures table."""
    op.drop_index("ix_paper_figure_chat", table_name="paper_figures")
    op.drop_index("ix_paper_figure_paper", table_name="paper_figures")
    op.drop_table("paper_figures")
