"""Initial schema for profiles and interviews.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-04-01 00:00:00.000000

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "profiles" not in existing_tables:
        op.create_table(
            "profiles",
            sa.Column("id", sa.String(), nullable=False),
            sa.Column(
                "user_id",
                sa.String(),
                nullable=False,
                server_default="dev-local",
            ),
            sa.Column("payload", sa.Text(), nullable=False),
            sa.Column("created_at", sa.String(), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_profiles_user_id", "profiles", ["user_id"], unique=False)
    else:
        profile_cols = {c["name"] for c in inspector.get_columns("profiles")}
        missing = {"id", "payload", "created_at"} - profile_cols
        if missing:
            raise RuntimeError(
                f"Existing 'profiles' table is missing required columns: {sorted(missing)}"
            )
        if "user_id" not in profile_cols:
            op.add_column(
                "profiles",
                sa.Column(
                    "user_id",
                    sa.String(),
                    nullable=False,
                    server_default="dev-local",
                ),
            )
        profile_indexes = {idx["name"] for idx in inspector.get_indexes("profiles")}
        if "ix_profiles_user_id" not in profile_indexes:
            op.create_index("ix_profiles_user_id", "profiles", ["user_id"], unique=False)

    if "interviews" not in existing_tables:
        op.create_table(
            "interviews",
            sa.Column("id", sa.String(), nullable=False),
            sa.Column(
                "user_id",
                sa.String(),
                nullable=False,
                server_default="dev-local",
            ),
            sa.Column("gateway_session_id", sa.String(), nullable=True),
            sa.Column("payload", sa.Text(), nullable=False),
            sa.Column("updated_at", sa.String(), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_interviews_user_id", "interviews", ["user_id"], unique=False)
        op.create_index(
            "ix_interviews_gateway_session_id",
            "interviews",
            ["gateway_session_id"],
            unique=False,
        )
    else:
        interview_cols = {c["name"] for c in inspector.get_columns("interviews")}
        missing = {"id", "payload", "updated_at"} - interview_cols
        if missing:
            raise RuntimeError(
                f"Existing 'interviews' table is missing required columns: {sorted(missing)}"
            )
        if "user_id" not in interview_cols:
            op.add_column(
                "interviews",
                sa.Column(
                    "user_id",
                    sa.String(),
                    nullable=False,
                    server_default="dev-local",
                ),
            )
        if "gateway_session_id" not in interview_cols:
            op.add_column(
                "interviews",
                sa.Column("gateway_session_id", sa.String(), nullable=True),
            )
        interview_indexes = {idx["name"] for idx in inspector.get_indexes("interviews")}
        if "ix_interviews_user_id" not in interview_indexes:
            op.create_index("ix_interviews_user_id", "interviews", ["user_id"], unique=False)
        if "ix_interviews_gateway_session_id" not in interview_indexes:
            op.create_index(
                "ix_interviews_gateway_session_id",
                "interviews",
                ["gateway_session_id"],
                unique=False,
            )


def downgrade() -> None:
    op.drop_index("ix_interviews_gateway_session_id", table_name="interviews")
    op.drop_index("ix_interviews_user_id", table_name="interviews")
    op.drop_table("interviews")

    op.drop_index("ix_profiles_user_id", table_name="profiles")
    op.drop_table("profiles")
