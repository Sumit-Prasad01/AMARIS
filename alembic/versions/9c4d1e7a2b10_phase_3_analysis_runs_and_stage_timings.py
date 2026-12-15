"""phase 3 analysis runs and stage timings

Revision ID: 9c4d1e7a2b10
Revises: 5799ecd4ee6c
Create Date: 2026-12-15 15:08:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "9c4d1e7a2b10"
down_revision: Union[str, Sequence[str], None] = "5799ecd4ee6c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "analysis_runs",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("chat_id", sa.UUID(), nullable=False),
        sa.Column("llm_id", sa.String(length=100), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column(
            "started_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(["chat_id"], ["chats.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_analysis_runs_chat_started", "analysis_runs", ["chat_id", "started_at"], unique=False
    )
    op.create_index(op.f("ix_analysis_runs_chat_id"), "analysis_runs", ["chat_id"], unique=False)

    op.create_table(
        "analysis_stage_runs",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("run_id", sa.UUID(), nullable=False),
        sa.Column("chat_id", sa.UUID(), nullable=False),
        sa.Column("paper_id", sa.UUID(), nullable=True),
        sa.Column("stage", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column(
            "started_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=True
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(["run_id"], ["analysis_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_analysis_stage_runs_chat_id"), "analysis_stage_runs", ["chat_id"], unique=False
    )
    op.create_index(
        op.f("ix_analysis_stage_runs_paper_id"), "analysis_stage_runs", ["paper_id"], unique=False
    )
    op.create_index(
        op.f("ix_analysis_stage_runs_run_id"), "analysis_stage_runs", ["run_id"], unique=False
    )
    op.create_index(
        "ix_stage_runs_run_started", "analysis_stage_runs", ["run_id", "started_at"], unique=False
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_stage_runs_run_started", table_name="analysis_stage_runs")
    op.drop_index(op.f("ix_analysis_stage_runs_run_id"), table_name="analysis_stage_runs")
    op.drop_index(op.f("ix_analysis_stage_runs_paper_id"), table_name="analysis_stage_runs")
    op.drop_index(op.f("ix_analysis_stage_runs_chat_id"), table_name="analysis_stage_runs")
    op.drop_table("analysis_stage_runs")
    op.drop_index(op.f("ix_analysis_runs_chat_id"), table_name="analysis_runs")
    op.drop_index("ix_analysis_runs_chat_started", table_name="analysis_runs")
    op.drop_table("analysis_runs")
