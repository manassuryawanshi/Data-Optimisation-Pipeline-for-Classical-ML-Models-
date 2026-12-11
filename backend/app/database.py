from datetime import datetime, timezone
from typing import Generator
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from app.config import ensure_directories, settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


class Dataset(Base):
    """Represents an uploaded original tabular dataset (never mutated in-place)."""

    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_path = Column(Text, nullable=False)
    source_file_path = Column(Text, nullable=True)
    import_metadata_json = Column(Text, nullable=True)
    file_size_bytes = Column(Integer, nullable=False)
    row_count = Column(Integer, nullable=False)
    column_count = Column(Integer, nullable=False)
    memory_usage_bytes = Column(Integer, nullable=False)
    target_column = Column(String(255), nullable=True)
    excluded_modelling_columns_json = Column(Text, nullable=False, default="[]")
    description = Column(Text, nullable=True)
    schema_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    versions = relationship("DatasetVersion", back_populates="dataset", cascade="all, delete-orphan")
    analyses = relationship("AnalysisRun", back_populates="dataset", cascade="all, delete-orphan")
    recommendations = relationship("Recommendation", back_populates="dataset", cascade="all, delete-orphan")
    transformations = relationship("TransformationLog", back_populates="dataset", cascade="all, delete-orphan")


class DatasetVersion(Base):
    """Tracks original and optimised dataset versions."""

    __tablename__ = "dataset_versions"

    id = Column(String(36), primary_key=True, index=True)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version_number = Column(Integer, nullable=False)
    is_original = Column(Boolean, default=False, nullable=False)
    file_path = Column(Text, nullable=False)
    row_count = Column(Integer, nullable=False)
    column_count = Column(Integer, nullable=False)
    memory_usage_bytes = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    dataset = relationship("Dataset", back_populates="versions")


class AnalysisRun(Base):
    """Stores JSON results of profiling, quality, statistical, and semantic analysis."""

    __tablename__ = "analysis_runs"

    id = Column(String(36), primary_key=True, index=True)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    analysis_type = Column(String(64), nullable=False, index=True)
    status = Column(String(32), nullable=False, default="completed")
    result_json = Column(Text, nullable=False)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    dataset = relationship("Dataset", back_populates="analyses")


class Recommendation(Base):
    """Stores evidence-based recommendations and human-in-the-loop review decisions."""

    __tablename__ = "recommendations"

    id = Column(String(36), primary_key=True, index=True)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    feature_name = Column(String(255), nullable=False)
    decision_category = Column(String(32), nullable=False)  # KEEP, REMOVE, TRANSFORM, COMBINE, REVIEW
    explanation = Column(Text, nullable=False)
    statistical_evidence_json = Column(Text, nullable=False)
    semantic_evidence_json = Column(Text, nullable=True)
    risk_level = Column(String(32), nullable=False)  # low, medium, high
    confidence_score = Column(Float, nullable=False)
    expected_impact = Column(Text, nullable=False)
    suggested_action_json = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="pending")  # pending, approved, rejected, modified
    execution_status = Column(String(32), nullable=False, default="not_applied")  # not_applied, applied, failed
    user_modified_action_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    dataset = relationship("Dataset", back_populates="recommendations")


class TransformationLog(Base):
    """Immutable audit log of every applied transformation."""

    __tablename__ = "transformation_logs"

    id = Column(String(36), primary_key=True, index=True)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    source_version_id = Column(String(36), nullable=False)
    target_version_id = Column(String(36), nullable=False)
    transformation_type = Column(String(64), nullable=False)
    affected_columns_json = Column(Text, nullable=False)
    parameters_json = Column(Text, nullable=False)
    affected_rows = Column(Integer, nullable=False, default=0)
    approval_status = Column(String(32), nullable=False)
    execution_status = Column(String(32), nullable=False, default="applied")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    dataset = relationship("Dataset", back_populates="transformations")


def get_engine(database_url: str | None = None):
    """Create a SQLAlchemy engine for the configured SQLite database."""
    url = database_url or settings.database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args)


ensure_directories()
engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Create all database tables and apply lightweight column migrations."""
    ensure_directories()
    Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    migrations = [
        ("datasets", "source_file_path", "TEXT"),
        ("datasets", "import_metadata_json", "TEXT"),
        ("datasets", "excluded_modelling_columns_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("recommendations", "execution_status", "VARCHAR(32) NOT NULL DEFAULT 'not_applied'"),
        ("transformation_logs", "affected_rows", "INTEGER NOT NULL DEFAULT 0"),
        ("transformation_logs", "execution_status", "VARCHAR(32) NOT NULL DEFAULT 'applied'"),
    ]
    with engine.begin() as conn:
        for table, col_name, col_def in migrations:
            existing_cols = {c["name"] for c in inspector.get_columns(table)}
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}"))


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
