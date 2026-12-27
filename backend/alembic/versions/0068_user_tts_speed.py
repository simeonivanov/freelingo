"""Add per-user local TTS speed preference.

Revision ID: 0068_user_tts_speed
Revises: 0067_subscription_provider
"""

import sqlalchemy as sa

from alembic import op

revision = "0068_user_tts_speed"
down_revision = "0067_subscription_provider"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("tts_speed", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("users", "tts_speed")
