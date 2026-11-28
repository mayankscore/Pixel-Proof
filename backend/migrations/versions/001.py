"""Initial database migration for PixelProof shield records."""

from alembic import op
import sqlalchemy as sa
revision = "001"
down_revision = None

def upgrade():
    """Create the shield record table and indexes used for lookups and history sorting."""
    op.create_table("shield_records", sa.Column("id", sa.String(11), primary_key=True),
        *[sa.Column(k, sa.String(n), nullable=False) for k,n in
          [("original_filename",255),("original_path",512),("shielded_path",512),("strength",16),
           ("original_sha256",64),("shielded_sha256",64)]],
        *[sa.Column(k,sa.Integer,nullable=False) for k in ("width","height","faces_detected","processing_ms")],
        sa.Column("watermark_verified",sa.Boolean,nullable=False),
        sa.Column("created_at",sa.DateTime(timezone=True),nullable=False,server_default=sa.func.now()))
    for key in ("shielded_sha256","created_at"):
        op.create_index("ix_shield_records_"+key,"shield_records",[key])

def downgrade():
    """Remove the shield record table and all of its associated indexes."""
    op.drop_table("shield_records")

