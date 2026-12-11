import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.config import settings
from app.data_quality.analyzer import analyze_data_quality
from app.database import AnalysisRun, Dataset, get_db
from app.ingestion.loader import load_dataframe
from app.profiling.profiler import profile_dataset
from app.relationship_analysis.graph_builder import build_relationship_analysis
from app.schemas.analysis import (
    DataQualityResponse,
    DatasetProfileResponse,
    RelationshipAnalysisResponse,
)
from app.schemas.dataset import ColumnSchemaInfo
from app.schemas.semantic import SemanticAnalysisResponse
from app.semantic_analysis.ollama_client import (
    build_compact_metadata_context,
    query_ollama_semantic,
)
from app.semantic_analysis.verifier import verify_semantic_hypotheses

router = APIRouter(prefix="/datasets/{dataset_id}", tags=["analysis"])


def _get_dataset_or_404(dataset_id: str, db: Session) -> Dataset:
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    return dataset


def _save_analysis_run(db: Session, dataset_id: str, analysis_type: str, result_json: str) -> None:
    existing = (
        db.query(AnalysisRun)
        .filter(AnalysisRun.dataset_id == dataset_id, AnalysisRun.analysis_type == analysis_type)
        .first()
    )
    if existing:
        existing.result_json = result_json
        existing.status = "completed"
        existing.error_message = None
    else:
        db.add(
            AnalysisRun(
                id=str(uuid.uuid4()),
                dataset_id=dataset_id,
                analysis_type=analysis_type,
                status="completed",
                result_json=result_json,
            )
        )


def _get_cached_or_compute(
    dataset: Dataset,
    analysis_type: str,
    db: Session,
):
    run = (
        db.query(AnalysisRun)
        .filter(AnalysisRun.dataset_id == dataset.id, AnalysisRun.analysis_type == analysis_type)
        .first()
    )
    if run and run.status == "completed":
        return json.loads(run.result_json)
    return None


@router.post("/analyze/statistical")
def run_statistical_analysis(dataset_id: str, db: Session = Depends(get_db)) -> dict:
    """Run profiling, data-quality analysis, and statistical relationship analysis."""
    dataset = _get_dataset_or_404(dataset_id, db)
    df = load_dataframe(dataset.file_path)

    profile = profile_dataset(dataset.id, df)
    quality = analyze_data_quality(dataset.id, df, profile)
    relationships = build_relationship_analysis(dataset.id, df, profile, dataset.target_column)

    _save_analysis_run(db, dataset.id, "profile", profile.model_dump_json())
    _save_analysis_run(db, dataset.id, "quality", quality.model_dump_json())
    _save_analysis_run(db, dataset.id, "relationships", relationships.model_dump_json())
    db.commit()

    return {
        "dataset_id": dataset.id,
        "status": "completed",
        "profile_summary": {
            "row_count": profile.row_count,
            "column_count": profile.column_count,
            "duplicate_row_count": profile.duplicate_row_count,
            "total_missing_pct": profile.total_missing_pct,
        },
        "quality_summary": {
            "total_findings": quality.total_findings,
            "high": quality.high_severity_count,
            "medium": quality.medium_severity_count,
            "low": quality.low_severity_count,
        },
        "relationship_summary": {
            "graph_nodes": len(relationships.graph_nodes),
            "graph_edges": len(relationships.graph_edges),
            "redundancy_clusters": len(relationships.redundancy_clusters),
        },
    }


@router.get("/profile", response_model=DatasetProfileResponse)
def get_dataset_profile(dataset_id: str, db: Session = Depends(get_db)) -> DatasetProfileResponse:
    """Return cached or freshly computed dataset profile."""
    dataset = _get_dataset_or_404(dataset_id, db)
    cached = _get_cached_or_compute(dataset, "profile", db)
    if cached:
        return DatasetProfileResponse(**cached)

    df = load_dataframe(dataset.file_path)
    profile = profile_dataset(dataset.id, df)
    _save_analysis_run(db, dataset.id, "profile", profile.model_dump_json())
    db.commit()
    return profile


@router.get("/quality", response_model=DataQualityResponse)
def get_data_quality(dataset_id: str, db: Session = Depends(get_db)) -> DataQualityResponse:
    """Return cached or freshly computed data-quality findings."""
    dataset = _get_dataset_or_404(dataset_id, db)
    cached = _get_cached_or_compute(dataset, "quality", db)
    if cached:
        return DataQualityResponse(**cached)

    df = load_dataframe(dataset.file_path)
    profile = profile_dataset(dataset.id, df)
    quality = analyze_data_quality(dataset.id, df, profile)
    _save_analysis_run(db, dataset.id, "profile", profile.model_dump_json())
    _save_analysis_run(db, dataset.id, "quality", quality.model_dump_json())
    db.commit()
    return quality


@router.get("/relationships", response_model=RelationshipAnalysisResponse)
def get_relationships(dataset_id: str, db: Session = Depends(get_db)) -> RelationshipAnalysisResponse:
    """Return cached or freshly computed statistical relationships, VIF, and NetworkX graph."""
    dataset = _get_dataset_or_404(dataset_id, db)
    cached = _get_cached_or_compute(dataset, "relationships", db)
    if cached:
        return RelationshipAnalysisResponse(**cached)

    df = load_dataframe(dataset.file_path)
    profile = profile_dataset(dataset.id, df)
    relationships = build_relationship_analysis(dataset.id, df, profile, dataset.target_column)
    _save_analysis_run(db, dataset.id, "profile", profile.model_dump_json())
    _save_analysis_run(db, dataset.id, "relationships", relationships.model_dump_json())
    db.commit()
    return relationships


@router.post("/analyze/semantic", response_model=SemanticAnalysisResponse)
async def run_semantic_analysis(dataset_id: str, db: Session = Depends(get_db)) -> SemanticAnalysisResponse:
    """Run local Ollama (qwen3:4b) semantic interpretation and verify hypotheses in Python."""
    dataset = _get_dataset_or_404(dataset_id, db)
    df = load_dataframe(dataset.file_path)

    cached_profile = _get_cached_or_compute(dataset, "profile", db)
    profile = DatasetProfileResponse(**cached_profile) if cached_profile else profile_dataset(dataset.id, df)

    cached_rels = _get_cached_or_compute(dataset, "relationships", db)
    relationships = (
        RelationshipAnalysisResponse(**cached_rels)
        if cached_rels
        else build_relationship_analysis(dataset.id, df, profile, dataset.target_column)
    )

    schema_info = [ColumnSchemaInfo(**c) for c in json.loads(dataset.schema_json)]
    metadata = build_compact_metadata_context(
        profile=profile,
        schema_info=schema_info,
        relationships=relationships,
        description=dataset.description,
        target_column=dataset.target_column,
    )

    llm_output, ollama_available, error_message = await query_ollama_semantic(metadata)
    if not ollama_available:
        response = SemanticAnalysisResponse(
            dataset_id=dataset.id,
            status="unavailable",
            model_used=settings.ollama_model,
            ollama_available=False,
            error_message=error_message,
        )
        _save_analysis_run(db, dataset.id, "semantic", response.model_dump_json())
        db.commit()
        return response

    if llm_output is None:
        response = SemanticAnalysisResponse(
            dataset_id=dataset.id,
            status="error",
            model_used=settings.ollama_model,
            ollama_available=True,
            error_message=error_message,
        )
        _save_analysis_run(db, dataset.id, "semantic", response.model_dump_json())
        db.commit()
        return response

    verified = verify_semantic_hypotheses(
        df=df,
        profile=profile,
        relationships=relationships,
        hypotheses=llm_output.relationship_hypotheses,
    )

    response = SemanticAnalysisResponse(
        dataset_id=dataset.id,
        status="completed",
        model_used=settings.ollama_model,
        ollama_available=True,
        overall_domain_summary=llm_output.overall_domain_summary,
        column_interpretations=llm_output.column_interpretations,
        verified_hypotheses=verified,
    )
    _save_analysis_run(db, dataset.id, "semantic", response.model_dump_json())
    db.commit()
    return response


@router.get("/semantic", response_model=SemanticAnalysisResponse)
def get_semantic_analysis(dataset_id: str, db: Session = Depends(get_db)) -> SemanticAnalysisResponse:
    """Return cached semantic analysis results if available."""
    dataset = _get_dataset_or_404(dataset_id, db)
    cached = _get_cached_or_compute(dataset, "semantic", db)
    if cached:
        return SemanticAnalysisResponse(**cached)
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Semantic analysis has not been run for this dataset yet.",
    )
