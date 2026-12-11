from typing import Any
from pydantic import BaseModel, Field


class DatasetComparison(BaseModel):
    original_rows: int
    optimised_rows: int
    original_columns: int
    optimised_columns: int
    original_missing_cells: int
    optimised_missing_cells: int
    missing_reduction_pct: float
    original_duplicate_rows: int
    optimised_duplicate_rows: int
    duplicate_reduction_pct: float
    original_memory_bytes: int
    optimised_memory_bytes: int
    memory_reduction_pct: float
    removed_columns: list[str]
    retained_columns: list[str]
    dtype_changes: list[dict[str, str]]
    transformation_count: int


class ModelMetrics(BaseModel):
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    roc_auc: float | None = None
    pr_auc: float | None = None
    confusion_matrix: list[list[int]] | None = None
    mae: float | None = None
    mse: float | None = None
    rmse: float | None = None
    r2: float | None = None


class DownstreamEvaluationResult(BaseModel):
    available: bool
    task_type: str | None = None  # classification, regression
    model_name: str | None = None
    train_rows: int = 0
    test_rows: int = 0
    class_distribution: dict[str, int] | None = None
    excluded_modelling_columns: list[str] = Field(default_factory=list)
    original_metrics: ModelMetrics | None = None
    optimised_metrics: ModelMetrics | None = None
    note: str


class ValidationResponse(BaseModel):
    dataset_id: str
    original_version_number: int = 0
    optimised_version_number: int
    has_optimised_version: bool = True
    comparison: DatasetComparison
    downstream_evaluation: DownstreamEvaluationResult
    report_markdown: str | None = None
