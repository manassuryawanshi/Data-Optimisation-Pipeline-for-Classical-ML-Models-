from typing import Any
from pydantic import BaseModel, Field


class ColumnSemanticInterpretation(BaseModel):
    column_name: str
    observed_evidence: str
    semantic_meaning: str
    feature_role: str  # identifier, measurement, category, timestamp, derived_value, target_candidate, constant, noise, unknown
    llm_confidence: float = Field(ge=0.0, le=1.0)
    confidence_rationale: str
    uncertainty_note: str | None = None


class SemanticRelationshipHypothesis(BaseModel):
    source_feature: str
    related_feature: str
    relationship_type: str  # derived_formula, unit_conversion, semantic_redundancy, temporal_link, conceptual_association, composite_component
    explanation: str
    supporting_context: str
    llm_confidence: float = Field(ge=0.0, le=1.0)
    suggested_verification_method: str


class SemanticAnalysisLLMOutput(BaseModel):
    overall_domain_summary: str
    column_interpretations: list[ColumnSemanticInterpretation] = Field(default_factory=list)
    relationship_hypotheses: list[SemanticRelationshipHypothesis] = Field(default_factory=list)


class VerifiedHypothesis(BaseModel):
    hypothesis: SemanticRelationshipHypothesis
    verification_status: str  # verified, partially_supported, inconclusive, not_supported, unverifiable
    distinction_category: str  # mathematically_dependent, composite_formula, temporal_derived, genuinely_redundant, statistically_correlated, semantically_similar_only, unverified
    verification_metrics: dict[str, Any] = Field(default_factory=dict)
    verification_summary: str


class SemanticAnalysisResponse(BaseModel):
    dataset_id: str
    status: str  # completed, unavailable, error
    model_used: str
    ollama_available: bool
    error_message: str | None = None
    overall_domain_summary: str | None = None
    column_interpretations: list[ColumnSemanticInterpretation] = Field(default_factory=list)
    verified_hypotheses: list[VerifiedHypothesis] = Field(default_factory=list)
