"""SQLAlchemy database configuration and shield record model."""

import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, String, Integer, Boolean, DateTime, func
from sqlalchemy.orm import DeclarativeBase

# Load private application settings from the backend directory before creating the database engine.
load_dotenv(Path(__file__).with_name(".env"))
engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)

class Base(DeclarativeBase):
    """Base class that SQLAlchemy uses to discover and manage the application's ORM models."""
    pass

class Shield(Base):
    """Database record for an uploaded image and the shielded result produced from it."""
    __tablename__ = "shield_records"
    id = Column(String(11), primary_key=True)
    original_filename = Column(String(255), nullable=False)
    original_path = Column(String(512), nullable=False)
    shielded_path = Column(String(512), nullable=False)
    strength = Column(String(16), nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    faces_detected = Column(Integer, nullable=False)
    watermark_verified = Column(Boolean, nullable=False)
    original_sha256 = Column(String(64), nullable=False)
    shielded_sha256 = Column(String(64), nullable=False, index=True)
    processing_ms = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), index=True)

