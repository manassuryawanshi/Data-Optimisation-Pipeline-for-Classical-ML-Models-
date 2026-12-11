import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.database import Dataset, DatasetVersion, Recommendation, TransformationLog, get_db
from app.ingestion.loader import load_dataframe
from app.optimisation.pipeline import apply_approved_transformations
from app.schemas.optimisation import DatasetVersionOut, OptimiseResponse, TransformationLogOut

router = APIRouter(prefix="/datasets/{dataset_id}", tags=["optimisation"])


def _get_dataset_or_404(dataset_id: str, db: Session) -> Dataset:
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    return dataset


@router.post("/optimise", response_model=OptimiseResponse)
def optimise_dataset(dataset_id: str, db: Session = Depends(get_db)) -> OptimiseResponse:
    """Apply all approved/modified recommendations to produce a new optimised dataset version."""
    dataset = _get_dataset_or_404(dataset_id, db)

    approved = (
        db.query(Recommendation)
        .filter(
            Recommendation.dataset_id == dataset.id,
            Recommendation.status.in_(["approved", "modified"]),
            Recommendation.execution_status == "not_applied",
        )
        .all()
    )
    if not approved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No pending-execution approved recommendations to apply.",
        )

    latest_version = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.dataset_id == dataset.id)
        .order_by(DatasetVersion.version_number.desc())
        .first()
    )
    next_ver_num = (latest_version.version_number + 1) if latest_version else 1
    source_ver_id = latest_version.id if latest_version else dataset.id
    source_file = latest_version.file_path if latest_version else dataset.file_path

    df = load_dataframe(source_file)
    rows_before, cols_before = int(len(df)), int(len(df.columns))

    rec_payloads = [
        {
            "id": r.id,
            "status": r.status,
            "action_payload": json.loads(
                r.user_modified_action_json if (r.status == "modified" and r.user_modified_action_json) else r.suggested_action_json
            ),
        }
        for r in approved
    ]

    opt_df, applied_logs, newly_excluded, skipped_logs = apply_approved_transformations(
        df=df,
        approved_recs=rec_payloads,
        target_column=dataset.target_column,
    )

    if not applied_logs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Approved recommendations produced no executable data transformations (e.g., only KEEP/REVIEW).",
        )

    existing_excluded = json.loads(dataset.excluded_modelling_columns_json or "[]")
    merged_excluded = sorted(set(existing_excluded) | set(newly_excluded))
    dataset.excluded_modelling_columns_json = json.dumps(merged_excluded)

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    new_version_id = str(uuid.uuid4())
    out_path = settings.processed_dir / f"{dataset.id}_v{next_ver_num}_{dataset.original_filename}"
    opt_df.to_csv(out_path, index=False)

    new_version = DatasetVersion(
        id=new_version_id,
        dataset_id=dataset.id,
        version_number=next_ver_num,
        is_original=False,
        file_path=str(out_path),
        row_count=int(len(opt_df)),
        column_count=int(len(opt_df.columns)),
        memory_usage_bytes=int(opt_df.memory_usage(deep=True).sum()),
    )
    db.add(new_version)

    applied_rec_ids = {entry.get("rec_id") for entry in applied_logs if entry.get("rec_id")}
    skipped_rec_ids = {entry.get("rec_id") for entry in skipped_logs if entry.get("rec_id")}
    for rec in approved:
        if rec.id in applied_rec_ids:
            rec.execution_status = "applied"
        elif rec.id in skipped_rec_ids:
            rec.execution_status = "skipped"

    log_records: list[TransformationLog] = []
    for entry in applied_logs:
        log = TransformationLog(
            id=str(uuid.uuid4()),
            dataset_id=dataset.id,
            source_version_id=source_ver_id,
            target_version_id=new_version_id,
            transformation_type=entry["transformation_type"],
            affected_columns_json=json.dumps(entry["affected_columns"]),
            parameters_json=json.dumps(entry["parameters"]),
            affected_rows=entry.get("affected_rows", 0),
            approval_status=entry["approval_status"],
            execution_status="applied",
        )
        db.add(log)
        log_records.append(log)

    db.commit()
    db.refresh(new_version)
    for l in log_records:
        db.refresh(l)

    return OptimiseResponse(
        dataset_id=dataset.id,
        version=DatasetVersionOut(
            id=new_version.id,
            dataset_id=new_version.dataset_id,
            version_number=new_version.version_number,
            is_original=new_version.is_original,
            row_count=new_version.row_count,
            column_count=new_version.column_count,
            memory_usage_bytes=new_version.memory_usage_bytes,
            created_at=new_version.created_at,
        ),
        applied_transformations=[
            TransformationLogOut(
                id=l.id,
                dataset_id=l.dataset_id,
                source_version_id=l.source_version_id,
                target_version_id=l.target_version_id,
                transformation_type=l.transformation_type,
                affected_columns=json.loads(l.affected_columns_json),
                parameters=json.loads(l.parameters_json),
                affected_rows=l.affected_rows,
                approval_status=l.approval_status,
                execution_status=l.execution_status,
                created_at=l.created_at,
            )
            for l in log_records
        ],
        skipped_transformations=skipped_logs,
        rows_before=rows_before,
        rows_after=new_version.row_count,
        columns_before=cols_before,
        columns_after=new_version.column_count,
    )


@router.get("/versions", response_model=list[DatasetVersionOut])
def list_versions(dataset_id: str, db: Session = Depends(get_db)) -> list[DatasetVersionOut]:
    """List all versions (original + optimised) for a dataset."""
    _get_dataset_or_404(dataset_id, db)
    versions = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.dataset_id == dataset_id)
        .order_by(DatasetVersion.version_number.asc())
        .all()
    )
    return [
        DatasetVersionOut(
            id=v.id,
            dataset_id=v.dataset_id,
            version_number=v.version_number,
            is_original=v.is_original,
            row_count=v.row_count,
            column_count=v.column_count,
            memory_usage_bytes=v.memory_usage_bytes,
            created_at=v.created_at,
        )
        for v in versions
    ]


@router.get("/transformations", response_model=list[TransformationLogOut])
def list_transformations(dataset_id: str, db: Session = Depends(get_db)) -> list[TransformationLogOut]:
    """List transformation audit logs for a dataset."""
    _get_dataset_or_404(dataset_id, db)
    logs = (
        db.query(TransformationLog)
        .filter(TransformationLog.dataset_id == dataset_id)
        .order_by(TransformationLog.created_at.asc())
        .all()
    )
    return [
        TransformationLogOut(
            id=l.id,
            dataset_id=l.dataset_id,
            source_version_id=l.source_version_id,
            target_version_id=l.target_version_id,
            transformation_type=l.transformation_type,
            affected_columns=json.loads(l.affected_columns_json),
            parameters=json.loads(l.parameters_json),
            affected_rows=l.affected_rows,
            approval_status=l.approval_status,
            execution_status=l.execution_status,
            created_at=l.created_at,
        )
        for l in logs
    ]


@router.get("/export")
def export_dataset_csv(
    dataset_id: str,
    version_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Download the latest optimised (or specified) CSV file."""
    dataset = _get_dataset_or_404(dataset_id, db)
    if version_id:
        version = (
            db.query(DatasetVersion)
            .filter(DatasetVersion.id == version_id, DatasetVersion.dataset_id == dataset.id)
            .first()
        )
    else:
        version = (
            db.query(DatasetVersion)
            .filter(DatasetVersion.dataset_id == dataset.id)
            .order_by(DatasetVersion.version_number.desc())
            .first()
        )

    if not version or not Path(version.file_path).exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset version file not found.")

    suffix = "original" if version.is_original else f"optimised_v{version.version_number}"
    download_name = f"{Path(dataset.original_filename).stem}_{suffix}.csv"
    return FileResponse(
        path=version.file_path,
        media_type="text/csv",
        filename=download_name,
    )
