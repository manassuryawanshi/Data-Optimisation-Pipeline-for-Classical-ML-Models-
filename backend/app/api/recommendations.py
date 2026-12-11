import json
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.data_quality.analyzer import analyze_data_quality
from app.database import AnalysisRun, Dataset, Recommendation, get_db
from app.decision_engine.engine import _confidence_band, generate_recommendations
from app.ingestion.loader import load_dataframe
from app.profiling.profiler import profile_dataset
from app.relationship_analysis.graph_builder import build_relationship_analysis
from app.schemas.analysis import (
    DataQualityResponse,
    DatasetProfileResponse,
    RelationshipAnalysisResponse,
)
from app.schemas.recommendation import RecommendationDecisionUpdate, RecommendationOut
from app.schemas.semantic import SemanticAnalysisResponse

router = APIRouter(prefix="/datasets/{dataset_id}/recommendations", tags=["recommendations"])


def _get_dataset_or_404(dataset_id: str, db: Session) -> Dataset:
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    return dataset


def _to_out(rec: Recommendation) -> RecommendationOut:
    return RecommendationOut(
        id=rec.id,
        dataset_id=rec.dataset_id,
        feature_name=rec.feature_name,
        decision_category=rec.decision_category,
        explanation=rec.explanation,
        statistical_evidence=json.loads(rec.statistical_evidence_json),
        semantic_evidence=json.loads(rec.semantic_evidence_json) if rec.semantic_evidence_json else None,
        risk_level=rec.risk_level,
        confidence_score=rec.confidence_score,
        confidence_band=_confidence_band(rec.confidence_score),
        expected_impact=rec.expected_impact,
        suggested_action=json.loads(rec.suggested_action_json),
        status=rec.status,
        execution_status=rec.execution_status,
        user_modified_action=json.loads(rec.user_modified_action_json) if rec.user_modified_action_json else None,
        created_at=rec.created_at,
        updated_at=rec.updated_at,
    )


@router.post("/generate", response_model=list[RecommendationOut])
def generate_dataset_recommendations(
    dataset_id: str,
    db: Session = Depends(get_db),
) -> list[RecommendationOut]:
    """Fuse statistical, quality, semantic, and target evidence into recommendations."""
    dataset = _get_dataset_or_404(dataset_id, db)
    df = load_dataframe(dataset.file_path)

    def _load_cached(atype: str):
        run = (
            db.query(AnalysisRun)
            .filter(AnalysisRun.dataset_id == dataset.id, AnalysisRun.analysis_type == atype)
            .first()
        )
        return json.loads(run.result_json) if (run and run.status == "completed") else None

    prof_json = _load_cached("profile")
    profile = DatasetProfileResponse(**prof_json) if prof_json else profile_dataset(dataset.id, df)

    qual_json = _load_cached("quality")
    quality = DataQualityResponse(**qual_json) if qual_json else analyze_data_quality(dataset.id, df, profile)

    rel_json = _load_cached("relationships")
    relationships = (
        RelationshipAnalysisResponse(**rel_json)
        if rel_json
        else build_relationship_analysis(dataset.id, df, profile, dataset.target_column)
    )

    sem_json = _load_cached("semantic")
    semantic = SemanticAnalysisResponse(**sem_json) if sem_json else None

    generated = generate_recommendations(
        profile=profile,
        quality=quality,
        relationships=relationships,
        semantic=semantic,
        target_column=dataset.target_column,
    )

    # Clear previous pending/old recommendations for clean regeneration
    db.query(Recommendation).filter(Recommendation.dataset_id == dataset.id).delete()

    created: list[Recommendation] = []
    for item in generated:
        rec = Recommendation(
            id=str(uuid.uuid4()),
            dataset_id=dataset.id,
            feature_name=item["feature_name"],
            decision_category=item["decision_category"],
            explanation=item["explanation"],
            statistical_evidence_json=json.dumps(item["statistical_evidence"]),
            semantic_evidence_json=json.dumps(item["semantic_evidence"]) if item["semantic_evidence"] else None,
            risk_level=item["risk_level"],
            confidence_score=item["confidence_score"],
            expected_impact=item["expected_impact"],
            suggested_action_json=json.dumps(item["suggested_action"]),
            status="pending",
        )
        db.add(rec)
        created.append(rec)

    db.commit()
    for r in created:
        db.refresh(r)
    return [_to_out(r) for r in created]


@router.get("", response_model=list[RecommendationOut])
def list_recommendations(dataset_id: str, db: Session = Depends(get_db)) -> list[RecommendationOut]:
    """List all recommendations for a dataset."""
    _get_dataset_or_404(dataset_id, db)
    recs = (
        db.query(Recommendation)
        .filter(Recommendation.dataset_id == dataset_id)
        .order_by(Recommendation.created_at.asc())
        .all()
    )
    return [_to_out(r) for r in recs]


@router.patch("/{rec_id}", response_model=RecommendationOut)
def update_recommendation_decision(
    dataset_id: str,
    rec_id: str,
    payload: RecommendationDecisionUpdate,
    db: Session = Depends(get_db),
) -> RecommendationOut:
    """Approve, reject, or modify a recommendation (human-in-the-loop)."""
    _get_dataset_or_404(dataset_id, db)
    rec = (
        db.query(Recommendation)
        .filter(Recommendation.id == rec_id, Recommendation.dataset_id == dataset_id)
        .first()
    )
    if not rec:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Recommendation not found.")

    if rec.execution_status == "applied":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot modify approval status after the transformation has already been applied.",
        )

    rec.status = payload.status
    if payload.user_modified_action is not None:
        rec.user_modified_action_json = json.dumps(payload.user_modified_action)
    rec.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(rec)
    return _to_out(rec)
