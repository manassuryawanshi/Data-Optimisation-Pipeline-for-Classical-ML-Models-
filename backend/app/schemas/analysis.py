from typing import Any
from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    name: str
    inferred_type: str
    pandas_dtype: str
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    cardinality_ratio: float
    top_values: list[dict[str, Any]] = Field(default_factory=list)
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    q25: float | None = None
    q75: float | None = None
    iqr: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None
    distribution_hint: str | None = None
    is_constant: bool = False
    is_near_constant: bool = False
    is_potential_identifier: bool = False


class DatasetProfileResponse(BaseModel):
    dataset_id: str
    row_count: int
    column_count: int
    memory_usage_bytes: int
    duplicate_row_count: int
    duplicate_row_pct: float
    total_missing_cells: int
    total_missing_pct: float
    type_counts: dict[str, int]
    columns: list[ColumnProfile]


class QualityFinding(BaseModel):
    id: str
    column_name: str
    issue_type: str
    severity: str  # low, medium, high
    description: str
    supporting_statistics: dict[str, Any]
    recommended_action: str
    confidence: float


class DataQualityResponse(BaseModel):
    dataset_id: str
    total_findings: int
    high_severity_count: int
    medium_severity_count: int
    low_severity_count: int
    findings: list[QualityFinding]


class StatisticalPair(BaseModel):
    source: str
    target: str
    pearson: float | None = None
    spearman: float | None = None
    mutual_information: float | None = None
    relationship_strength: float
    relationship_type: str


class VIFEntry(BaseModel):
    feature: str
    vif: float | None = None
    is_infinite: bool = False
    multicollinearity_risk: str  # low, moderate, high


class RedundancyCluster(BaseModel):
    cluster_id: str
    features: list[str]
    reason: str
    evidence: dict[str, Any]


class GraphNode(BaseModel):
    id: str
    label: str
    inferred_type: str
    missing_pct: float
    vif: float | None = None
    degree: int = 0
    is_target: bool = False


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    weight: float
    relationship_type: str
    metrics: dict[str, Any]


class RelationshipAnalysisResponse(BaseModel):
    dataset_id: str
    numerical_columns: list[str]
    pearson_matrix: dict[str, dict[str, float | None]]
    spearman_matrix: dict[str, dict[str, float | None]]
    mutual_info_pairs: list[StatisticalPair]
    vif_scores: list[VIFEntry]
    redundancy_clusters: list[RedundancyCluster]
    graph_nodes: list[GraphNode]
    graph_edges: list[GraphEdge]
    target_associations: list[dict[str, Any]] = Field(default_factory=list)
