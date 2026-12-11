from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class ColumnSchemaInfo(BaseModel):
    name: str
    inferred_type: str  # numerical, categorical, boolean, datetime, text
    pandas_dtype: str
    non_null_count: int
    null_count: int
    sample_values: list[str] = Field(default_factory=list)


class DatasetSummary(BaseModel):
    id: str
    name: str
    original_filename: str
    file_size_bytes: int
    row_count: int
    column_count: int
    memory_usage_bytes: int
    target_column: str | None = None
    description: str | None = None
    detected_format: str | None = None
    import_metadata: dict[str, Any] | None = None
    created_at: datetime


class DatasetDetail(DatasetSummary):
    schema_info: list[ColumnSchemaInfo]


class DatasetPreviewResponse(BaseModel):
    dataset_id: str
    total_rows: int
    total_columns: int
    offset: int
    limit: int
    columns: list[str]
    rows: list[dict[str, Any]]


class TargetColumnUpdate(BaseModel):
    target_column: str | None = None


class DatasetDescriptionUpdate(BaseModel):
    description: str | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    ollama_enabled: bool
    ollama_available: bool
    ollama_model: str
    ollama_model_ready: bool
    ollama_base_url: str


class HeaderSuggestionOut(BaseModel):
    original_label: str
    suggested_name: str
    confidence: str
    evidence: str
    source: str
    sample_values: list[str] = Field(default_factory=list)


class ImportInspectResponse(BaseModel):
    staging_id: str
    original_filename: str
    file_size_bytes: int
    detected_format: str
    detection_method: str
    needs_confirmation: bool
    available_sheets: list[str] = Field(default_factory=list)
    selected_sheet: str | None = None
    available_zip_entries: list[str] = Field(default_factory=list)
    selected_zip_entry: str | None = None
    delimiter: str | None = None
    has_header: bool = True
    header_source: str = "original"
    header_suggestions: list[HeaderSuggestionOut] = Field(default_factory=list)
    encoding: str | None = None
    missing_markers_detected: list[str] = Field(default_factory=list)
    generated_column_names: bool = False
    warnings: list[str] = Field(default_factory=list)
    row_count: int
    column_count: int
    columns: list[str] = Field(default_factory=list)
    schema_info: list[ColumnSchemaInfo] = Field(default_factory=list)
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)


class ConfirmImportRequest(BaseModel):
    staging_id: str
    sheet_name: str | None = None
    zip_entry: str | None = None
    delimiter: str | None = None
    has_header: bool | None = None
    encoding: str | None = None
    custom_columns: list[str] | None = None
    target_column: str | None = None
    description: str | None = None
