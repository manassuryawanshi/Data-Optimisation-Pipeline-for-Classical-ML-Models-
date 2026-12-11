from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class RecommendationOut(BaseModel):
    id: str
    dataset_id: str
    feature_name: str
    decision_category: str  # KEEP, REMOVE, TRANSFORM, COMBINE, REVIEW
    explanation: str
    statistical_evidence: dict[str, Any]
    semantic_evidence: dict[str, Any] | None = None
    risk_level: str  # low, medium, high
    confidence_score: float
    confidence_band: str  # high, medium, low
    expected_impact: str
    suggested_action: dict[str, Any]
    status: str  # pending, approved, rejected, modified
    execution_status: str = "not_applied"  # not_applied, applied, failed
    user_modified_action: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class RecommendationDecisionUpdate(BaseModel):
    status: str = Field(pattern="^(approved|rejected|modified|pending)$")
    user_modified_action: dict[str, Any] | None = None
