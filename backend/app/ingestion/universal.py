import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import settings
from app.ingestion.detector import detect_format
from app.ingestion.header_inference import infer_headers_for_dataframe
from app.ingestion.loader import _sanitize_value, extract_schema_info
from app.ingestion.parsers import (
    IngestionError,
    extract_zip_entry,
    inspect_zip_archive,
    list_excel_sheets,
    parse_arff,
    parse_delimited_text,
    parse_excel,
    parse_json_data,
    parse_parquet,
    parse_sas,
    parse_spss,
    parse_stata,
)

STAGING_DIR = settings.data_dir / "staging"


def _validate_size(content: bytes) -> None:
    if not content:
        raise IngestionError("Uploaded file is empty.")
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise IngestionError(f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.")


def _parse_any_bytes(
    filename: str,
    content: bytes,
    sheet_name: str | None = None,
    zip_entry: str | None = None,
    delimiter: str | None = None,
    has_header: bool | None = None,
    encoding: str | None = None,
    custom_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    fmt, method = detect_format(filename, content)
    if fmt == "unknown":
        raise IngestionError(f"Unsupported or unrecognized file format for '{Path(filename).name}'.")

    available_zip_entries: list[str] = []
    selected_zip_entry: str | None = None
    effective_name = filename
    effective_bytes = content
    effective_fmt = fmt

    if fmt == "zip":
        available_zip_entries = inspect_zip_archive(content)
        selected_zip_entry = zip_entry or available_zip_entries[0]
        effective_bytes = extract_zip_entry(content, selected_zip_entry)
        effective_name = selected_zip_entry
        effective_fmt, _ = detect_format(effective_name, effective_bytes)

    if effective_fmt in ("csv", "tsv", "delimited_text"):
        default_delim = "\t" if effective_fmt == "tsv" else ","
        df, meta = parse_delimited_text(
            effective_bytes,
            default_delim=default_delim,
            delimiter=delimiter,
            has_header=has_header,
            encoding=encoding,
            custom_columns=custom_columns,
        )
    elif effective_fmt in ("excel_xlsx", "excel_xls"):
        df, meta = parse_excel(
            effective_bytes,
            effective_fmt,
            sheet_name=sheet_name,
            has_header=has_header,
            custom_columns=custom_columns,
        )
    elif effective_fmt == "json":
        df, meta = parse_json_data(effective_bytes, custom_columns=custom_columns)
    elif effective_fmt == "arff":
        df, meta = parse_arff(effective_bytes, custom_columns=custom_columns)
    elif effective_fmt == "parquet":
        df, meta = parse_parquet(effective_bytes, custom_columns=custom_columns)
    elif effective_fmt == "stata":
        df, meta = parse_stata(effective_bytes, custom_columns=custom_columns)
    elif effective_fmt == "spss":
        df, meta = parse_spss(effective_bytes, custom_columns=custom_columns)
    elif effective_fmt == "sas":
        df, meta = parse_sas(effective_bytes, custom_columns=custom_columns)
    else:
        raise IngestionError(f"Unsupported inner format '{effective_fmt}'.")

    meta["detected_format"] = fmt
    meta["inner_format"] = effective_fmt if fmt == "zip" else None
    meta["detection_method"] = method
    meta["available_zip_entries"] = available_zip_entries
    meta["selected_zip_entry"] = selected_zip_entry

    # Intelligent header inference when file has no header and user hasn't supplied custom names
    if custom_columns and len(custom_columns) > 0:
        meta["header_source"] = "user_supplied"
        meta["header_suggestions"] = []
    elif not meta.get("has_header", True):
        suggestions = infer_headers_for_dataframe(df, use_llm=True)
        df.columns = [s.suggested_name for s in suggestions]
        meta["header_source"] = "system_inferred"
        meta["header_suggestions"] = [s.model_dump() for s in suggestions]
        meta["generated_column_names"] = True
    else:
        meta["header_source"] = "original"
        meta["header_suggestions"] = []

    return df, meta


def inspect_upload(
    filename: str,
    content: bytes,
    sheet_name: str | None = None,
    zip_entry: str | None = None,
    delimiter: str | None = None,
    has_header: bool | None = None,
    encoding: str | None = None,
    custom_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Stage the original file and inspect format, schema, warnings, and preview."""
    _validate_size(content)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    staging_id = str(uuid.uuid4())
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename or "upload").name)
    staged_path = STAGING_DIR / f"{staging_id}__{safe_name}"
    staged_path.write_bytes(content)

    # Also write sidecar metadata for staging lookup
    (STAGING_DIR / f"{staging_id}.json").write_text(
        json.dumps({"original_filename": Path(filename or "upload").name, "staged_path": str(staged_path)})
    )

    return inspect_staged(
        staging_id=staging_id,
        sheet_name=sheet_name,
        zip_entry=zip_entry,
        delimiter=delimiter,
        has_header=has_header,
        encoding=encoding,
        custom_columns=custom_columns,
    )


def inspect_staged(
    staging_id: str,
    sheet_name: str | None = None,
    zip_entry: str | None = None,
    delimiter: str | None = None,
    has_header: bool | None = None,
    encoding: str | None = None,
    custom_columns: list[str] | None = None,
) -> dict[str, Any]:
    meta_file = STAGING_DIR / f"{staging_id}.json"
    if not meta_file.exists():
        raise IngestionError("Staged upload session expired or not found.")
    staged_info = json.loads(meta_file.read_text())
    staged_path = Path(staged_info["staged_path"])
    content = staged_path.read_bytes()
    orig_name = staged_info["original_filename"]

    df, meta = _parse_any_bytes(
        filename=orig_name,
        content=content,
        sheet_name=sheet_name,
        zip_entry=zip_entry,
        delimiter=delimiter,
        has_header=has_header,
        encoding=encoding,
        custom_columns=custom_columns,
    )

    schema_info = extract_schema_info(df)
    preview_rows = [
        {str(col): _sanitize_value(row[col]) for col in df.columns}
        for _, row in df.head(15).iterrows()
    ]

    needs_confirmation = bool(
        meta.get("generated_column_names")
        or meta.get("delimiter_ambiguous")
        or meta.get("header_ambiguous")
        or len(meta.get("available_sheets", [])) > 1
        or len(meta.get("available_zip_entries", [])) > 1
        or meta.get("detected_format") == "delimited_text"
    )

    return {
        "staging_id": staging_id,
        "original_filename": orig_name,
        "file_size_bytes": len(content),
        "detected_format": meta["detected_format"],
        "detection_method": meta["detection_method"],
        "needs_confirmation": needs_confirmation,
        "available_sheets": meta.get("available_sheets", []),
        "selected_sheet": meta.get("worksheet"),
        "available_zip_entries": meta.get("available_zip_entries", []),
        "selected_zip_entry": meta.get("selected_zip_entry"),
        "delimiter": meta.get("delimiter"),
        "has_header": bool(meta.get("has_header", True)),
        "header_source": meta.get("header_source", "original"),
        "header_suggestions": meta.get("header_suggestions", []),
        "encoding": meta.get("encoding"),
        "missing_markers_detected": meta.get("missing_markers_detected", []),
        "generated_column_names": bool(meta.get("generated_column_names", False)),
        "warnings": meta.get("warnings", []),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "schema_info": schema_info,
        "preview_rows": preview_rows,
    }


def _persist_dataset(
    orig_name: str,
    content: bytes,
    df: pd.DataFrame,
    meta: dict[str, Any],
) -> dict[str, Any]:
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    dataset_id = str(uuid.uuid4())
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(orig_name).name)

    # Preserve untouched original uploaded file as immutable source
    source_path = settings.upload_dir / f"{dataset_id}_source_{safe_name}"
    source_path.write_bytes(content)

    # Store canonical UTF-8 CSV representation for deterministic downstream pandas pipeline
    canonical_path = settings.upload_dir / f"{dataset_id}_canonical.csv"
    df.to_csv(canonical_path, index=False)

    schema_info = extract_schema_info(df)
    memory_bytes = int(df.memory_usage(deep=True).sum())

    import_metadata = {
        "original_filename": Path(orig_name).name,
        "file_sha256": hashlib.sha256(content).hexdigest(),
        "detected_format": meta.get("detected_format"),
        "inner_format": meta.get("inner_format"),
        "detection_method": meta.get("detection_method"),
        "parser": meta.get("parser"),
        "worksheet": meta.get("worksheet"),
        "selected_zip_entry": meta.get("selected_zip_entry"),
        "delimiter": meta.get("delimiter"),
        "has_header": meta.get("has_header"),
        "header_source": meta.get("header_source", "original"),
        "header_suggestions": meta.get("header_suggestions", []),
        "encoding": meta.get("encoding"),
        "flattening_strategy": meta.get("flattening_strategy"),
        "arff_relation": meta.get("arff_relation"),
        "arff_nominal_attributes": meta.get("arff_nominal_attributes"),
        "missing_markers_detected": meta.get("missing_markers_detected", []),
        "generated_column_names": meta.get("generated_column_names", False),
        "warnings": meta.get("warnings", []),
    }

    return {
        "id": dataset_id,
        "name": Path(orig_name).stem,
        "original_filename": Path(orig_name).name,
        "file_path": str(canonical_path),
        "source_file_path": str(source_path),
        "import_metadata_json": json.dumps(import_metadata),
        "import_metadata": import_metadata,
        "file_size_bytes": len(content),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "memory_usage_bytes": memory_bytes,
        "schema_json": json.dumps([col.model_dump() for col in schema_info]),
        "schema_info": schema_info,
    }


def finalize_staged_import(
    staging_id: str,
    sheet_name: str | None = None,
    zip_entry: str | None = None,
    delimiter: str | None = None,
    has_header: bool | None = None,
    encoding: str | None = None,
    custom_columns: list[str] | None = None,
) -> dict[str, Any]:
    meta_file = STAGING_DIR / f"{staging_id}.json"
    if not meta_file.exists():
        raise IngestionError("Staged upload session expired or not found.")
    staged_info = json.loads(meta_file.read_text())
    staged_path = Path(staged_info["staged_path"])
    content = staged_path.read_bytes()
    orig_name = staged_info["original_filename"]

    df, meta = _parse_any_bytes(
        filename=orig_name,
        content=content,
        sheet_name=sheet_name,
        zip_entry=zip_entry,
        delimiter=delimiter,
        has_header=has_header,
        encoding=encoding,
        custom_columns=custom_columns,
    )
    result = _persist_dataset(orig_name, content, df, meta)

    # Clean up staging files
    if staged_path.exists():
        staged_path.unlink()
    if meta_file.exists():
        meta_file.unlink()
    return result


def direct_import(
    filename: str,
    content: bytes,
    sheet_name: str | None = None,
    zip_entry: str | None = None,
    delimiter: str | None = None,
    has_header: bool | None = None,
    encoding: str | None = None,
    custom_columns: list[str] | None = None,
) -> dict[str, Any]:
    _validate_size(content)
    df, meta = _parse_any_bytes(
        filename=filename,
        content=content,
        sheet_name=sheet_name,
        zip_entry=zip_entry,
        delimiter=delimiter,
        has_header=has_header,
        encoding=encoding,
        custom_columns=custom_columns,
    )
    return _persist_dataset(filename, content, df, meta)
