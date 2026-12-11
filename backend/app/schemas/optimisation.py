from datetime import datetime
from typing import Any
from pydantic import BaseModel


class DatasetVersionOut(BaseModel):
    id: str
    dataset_id: str
    version_number: int
    is_original: bool
    row_count: int
    column_count: int
    memory_usage_bytes: int
    created_at: datetime


class TransformationLogOut(BaseModel):
    id: str
    dataset_id: str
    source_version_id: str
    target_version_id: str
    transformation_type: str
    affected_columns: list[str]
    parameters: dict[str, Any]
    affected_rows: int = 0
    approval_status: str
    execution_status: str = "applied"
    created_at: datetime


class OptimiseResponse(BaseModel):
    dataset_id: str
    version: DatasetVersionOut
    applied_transformations: list[TransformationLogOut]
    skipped_transformations: list[dict[str, Any]] = []
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
