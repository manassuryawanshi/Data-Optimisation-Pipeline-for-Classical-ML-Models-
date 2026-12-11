import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.database import Dataset, DatasetVersion, get_db
from app.ingestion.loader import CSVValidationError, read_csv_preview
from app.ingestion.parsers import IngestionError
from app.ingestion.universal import (
    direct_import,
    finalize_staged_import,
    inspect_staged,
    inspect_upload,
)
from app.schemas.dataset import (
    ColumnSchemaInfo,
    ConfirmImportRequest,
    DatasetDescriptionUpdate,
    DatasetDetail,
    DatasetPreviewResponse,
    DatasetSummary,
    ImportInspectResponse,
    TargetColumnUpdate,
)

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _get_dataset_or_404(dataset_id: str, db: Session) -> Dataset:
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    return dataset


def _to_detail(dataset: Dataset) -> DatasetDetail:
    raw_schema = json.loads(dataset.schema_json)
    import_meta = json.loads(dataset.import_metadata_json) if dataset.import_metadata_json else None
    return DatasetDetail(
        id=dataset.id,
        name=dataset.name,
        original_filename=dataset.original_filename,
        file_size_bytes=dataset.file_size_bytes,
        row_count=dataset.row_count,
        column_count=dataset.column_count,
        memory_usage_bytes=dataset.memory_usage_bytes,
        target_column=dataset.target_column,
        description=dataset.description,
        detected_format=import_meta.get("detected_format") if import_meta else "csv",
        import_metadata=import_meta,
        created_at=dataset.created_at,
        schema_info=[ColumnSchemaInfo(**col) for col in raw_schema],
    )


def _create_dataset_record(
    db: Session,
    meta: dict,
    target_column: str | None = None,
    description: str | None = None,
) -> DatasetDetail:
    column_names = {col.name for col in meta["schema_info"]}
    if target_column and target_column not in column_names:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Target column '{target_column}' does not exist in the imported dataset.",
        )

    dataset = Dataset(
        id=meta["id"],
        name=meta["name"],
        original_filename=meta["original_filename"],
        file_path=meta["file_path"],
        source_file_path=meta.get("source_file_path"),
        import_metadata_json=meta.get("import_metadata_json"),
        file_size_bytes=meta["file_size_bytes"],
        row_count=meta["row_count"],
        column_count=meta["column_count"],
        memory_usage_bytes=meta["memory_usage_bytes"],
        target_column=target_column or None,
        description=description or None,
        schema_json=meta["schema_json"],
    )
    original_version = DatasetVersion(
        id=str(uuid.uuid4()),
        dataset_id=dataset.id,
        version_number=0,
        is_original=True,
        file_path=meta["file_path"],
        row_count=meta["row_count"],
        column_count=meta["column_count"],
        memory_usage_bytes=meta["memory_usage_bytes"],
    )
    db.add(dataset)
    db.add(original_version)
    db.commit()
    db.refresh(dataset)
    return _to_detail(dataset)


@router.post("/inspect", response_model=ImportInspectResponse)
async def inspect_dataset_upload(
    file: UploadFile = File(...),
    sheet_name: str | None = Form(default=None),
    zip_entry: str | None = Form(default=None),
    delimiter: str | None = Form(default=None),
    has_header: bool | None = Form(default=None),
    encoding: str | None = Form(default=None),
) -> ImportInspectResponse:
    """Stage an uploaded file, detect format/delimiter/header, and return preview & options."""
    content = await file.read()
    try:
        res = inspect_upload(
            filename=file.filename or "",
            content=content,
            sheet_name=sheet_name,
            zip_entry=zip_entry,
            delimiter=delimiter,
            has_header=has_header,
            encoding=encoding,
        )
        return ImportInspectResponse(**res)
    except (IngestionError, CSVValidationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/inspect/{staging_id}", response_model=ImportInspectResponse)
def reinspect_staged_dataset(
    staging_id: str,
    payload: ConfirmImportRequest,
) -> ImportInspectResponse:
    """Re-inspect a staged file with updated parser options (sheet, zip entry, delimiter, header, columns)."""
    try:
        res = inspect_staged(
            staging_id=staging_id,
            sheet_name=payload.sheet_name,
            zip_entry=payload.zip_entry,
            delimiter=payload.delimiter,
            has_header=payload.has_header,
            encoding=payload.encoding,
            custom_columns=payload.custom_columns,
        )
        return ImportInspectResponse(**res)
    except (IngestionError, CSVValidationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/confirm-import", response_model=DatasetDetail, status_code=status.HTTP_201_CREATED)
def confirm_staged_import(
    payload: ConfirmImportRequest,
    db: Session = Depends(get_db),
) -> DatasetDetail:
    """Finalize a staged universal import, preserving the immutable original source as v0."""
    try:
        meta = finalize_staged_import(
            staging_id=payload.staging_id,
            sheet_name=payload.sheet_name,
            zip_entry=payload.zip_entry,
            delimiter=payload.delimiter,
            has_header=payload.has_header,
            encoding=payload.encoding,
            custom_columns=payload.custom_columns,
        )
    except (IngestionError, CSVValidationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return _create_dataset_record(
        db=db,
        meta=meta,
        target_column=payload.target_column,
        description=payload.description,
    )


@router.post("/upload", response_model=DatasetDetail, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    target_column: str | None = Form(default=None),
    description: str | None = Form(default=None),
    sheet_name: str | None = Form(default=None),
    zip_entry: str | None = Form(default=None),
    delimiter: str | None = Form(default=None),
    has_header: bool | None = Form(default=None),
    encoding: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> DatasetDetail:
    """Direct single-step upload for CSV or any supported dataset format."""
    content = await file.read()
    try:
        meta = direct_import(
            filename=file.filename or "",
            content=content,
            sheet_name=sheet_name,
            zip_entry=zip_entry,
            delimiter=delimiter,
            has_header=has_header,
            encoding=encoding,
        )
    except (IngestionError, CSVValidationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return _create_dataset_record(
        db=db,
        meta=meta,
        target_column=target_column,
        description=description,
    )


@router.get("", response_model=list[DatasetSummary])
def list_datasets(db: Session = Depends(get_db)) -> list[DatasetSummary]:
    """List all uploaded datasets ordered by creation time descending."""
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    results = []
    for d in datasets:
        import_meta = json.loads(d.import_metadata_json) if d.import_metadata_json else None
        results.append(
            DatasetSummary(
                id=d.id,
                name=d.name,
                original_filename=d.original_filename,
                file_size_bytes=d.file_size_bytes,
                row_count=d.row_count,
                column_count=d.column_count,
                memory_usage_bytes=d.memory_usage_bytes,
                target_column=d.target_column,
                description=d.description,
                detected_format=import_meta.get("detected_format") if import_meta else "csv",
                import_metadata=import_meta,
                created_at=d.created_at,
            )
        )
    return results


@router.get("/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: str, db: Session = Depends(get_db)) -> DatasetDetail:
    """Retrieve metadata and inferred schema for a dataset."""
    dataset = _get_dataset_or_404(dataset_id, db)
    return _to_detail(dataset)


@router.get("/{dataset_id}/preview", response_model=DatasetPreviewResponse)
def preview_dataset(
    dataset_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> DatasetPreviewResponse:
    """Return paginated rows from the original dataset."""
    dataset = _get_dataset_or_404(dataset_id, db)
    preview = read_csv_preview(dataset.file_path, offset=offset, limit=limit)
    return DatasetPreviewResponse(dataset_id=dataset.id, **preview)


@router.patch("/{dataset_id}/target", response_model=DatasetDetail)
def update_target_column(
    dataset_id: str,
    payload: TargetColumnUpdate,
    db: Session = Depends(get_db),
) -> DatasetDetail:
    """Set or clear the target column for a dataset."""
    dataset = _get_dataset_or_404(dataset_id, db)
    if payload.target_column is not None:
        raw_schema = json.loads(dataset.schema_json)
        valid_cols = {col["name"] for col in raw_schema}
        if payload.target_column not in valid_cols:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Column '{payload.target_column}' not found in dataset.",
            )
    dataset.target_column = payload.target_column
    db.commit()
    db.refresh(dataset)
    return _to_detail(dataset)


@router.patch("/{dataset_id}/description", response_model=DatasetDetail)
def update_dataset_description(
    dataset_id: str,
    payload: DatasetDescriptionUpdate,
    db: Session = Depends(get_db),
) -> DatasetDetail:
    """Update optional user-provided dataset context description."""
    dataset = _get_dataset_or_404(dataset_id, db)
    dataset.description = payload.description
    db.commit()
    db.refresh(dataset)
    return _to_detail(dataset)


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: str, db: Session = Depends(get_db)) -> None:
    """Delete a dataset record and its stored files."""
    dataset = _get_dataset_or_404(dataset_id, db)
    if dataset.source_file_path:
        src_p = Path(dataset.source_file_path)
        if src_p.exists():
            src_p.unlink()
    for version in dataset.versions:
        path = Path(version.file_path)
        if path.exists():
            path.unlink()
    db.delete(dataset)
    db.commit()
