import io
import json
import math
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import settings
from app.schemas.dataset import ColumnSchemaInfo


class CSVValidationError(ValueError):
    """Raised when an uploaded CSV file fails validation or parsing."""


_DATE_HINT_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}")


def _read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Parse raw CSV bytes with encoding fallback and strict structural checks."""
    if not content or not content.strip():
        raise CSVValidationError("Uploaded CSV file is empty.")

    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = content.decode(encoding)
            df = pd.read_csv(io.StringIO(text), low_memory=False)
            if df.empty and len(df.columns) == 0:
                raise CSVValidationError("CSV file contains no columns or data.")
            if len(df.columns) == 0:
                raise CSVValidationError("CSV file has zero columns.")
            if len(df) == 0:
                raise CSVValidationError("CSV file contains headers but zero data rows.")
            # Ensure column names are clean strings
            df.columns = [str(col).strip() if str(col).strip() else f"unnamed_{i}" for i, col in enumerate(df.columns)]
            return df
        except CSVValidationError:
            raise
        except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            last_error = exc
            continue

    raise CSVValidationError(f"Could not parse CSV file: {last_error}")


def load_dataframe(file_path: str | Path) -> pd.DataFrame:
    """Load a stored CSV file into a pandas DataFrame safely."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin-1", low_memory=False)


def infer_column_type(series: pd.Series) -> str:
    """Infer high-level semantic/statistical column type."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        unique_vals = set(non_null.unique().tolist())
        if len(unique_vals) > 0 and unique_vals.issubset({0, 1, 0.0, 1.0}) and len(unique_vals) <= 2:
            return "boolean"
        return "numerical"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    non_null = series.dropna().astype(str).str.strip()
    if len(non_null) == 0:
        return "text"

    lowered_unique = set(non_null.str.lower().unique().tolist())
    if lowered_unique.issubset({"true", "false", "yes", "no", "y", "n", "0", "1"}) and len(lowered_unique) <= 2:
        return "boolean"

    sample = non_null.head(100)
    date_like_count = sum(1 for val in sample if _DATE_HINT_RE.match(val))
    if len(sample) > 0 and (date_like_count / len(sample)) >= 0.7:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.8:
            return "datetime"

    n_unique = non_null.nunique()
    avg_len = non_null.str.len().mean()
    if n_unique <= 50 or (len(non_null) > 0 and (n_unique / len(non_null)) < 0.3 and avg_len < 60):
        return "categorical"
    return "text"


def extract_schema_info(df: pd.DataFrame) -> list[ColumnSchemaInfo]:
    """Build column-level schema metadata without exposing full raw data."""
    schema: list[ColumnSchemaInfo] = []
    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        samples = [str(v)[:80] for v in non_null.head(3).tolist()]
        schema.append(
            ColumnSchemaInfo(
                name=str(col),
                inferred_type=infer_column_type(series),
                pandas_dtype=str(series.dtype),
                non_null_count=int(series.notna().sum()),
                null_count=int(series.isna().sum()),
                sample_values=samples,
            )
        )
    return schema


def _sanitize_value(val: Any) -> Any:
    """Convert pandas/numpy scalars and NaN/Inf values to JSON-safe Python types."""
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    if pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        fval = float(val)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return val


def save_uploaded_csv(filename: str, content: bytes) -> dict[str, Any]:
    """Validate, parse, and persist an immutable original CSV file."""
    if not filename or not filename.lower().endswith(".csv"):
        raise CSVValidationError("Only .csv files are supported.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise CSVValidationError(f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.")

    df = _read_csv_bytes(content)

    dataset_id = str(uuid.uuid4())
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename).name)
    stored_path = settings.upload_dir / f"{dataset_id}_{safe_name}"
    stored_path.write_bytes(content)

    schema_info = extract_schema_info(df)
    memory_bytes = int(df.memory_usage(deep=True).sum())

    return {
        "id": dataset_id,
        "name": Path(filename).stem,
        "original_filename": Path(filename).name,
        "file_path": str(stored_path),
        "file_size_bytes": len(content),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "memory_usage_bytes": memory_bytes,
        "schema_json": json.dumps([col.model_dump() for col in schema_info]),
        "schema_info": schema_info,
    }


def read_csv_preview(file_path: str | Path, offset: int = 0, limit: int = 50) -> dict[str, Any]:
    """Return a paginated, JSON-safe preview of a CSV file."""
    df = load_dataframe(file_path)
    total_rows = int(len(df))
    total_columns = int(len(df.columns))
    slice_df = df.iloc[offset : offset + limit]
    rows = [
        {str(col): _sanitize_value(row[col]) for col in df.columns}
        for _, row in slice_df.iterrows()
    ]
    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "offset": offset,
        "limit": limit,
        "columns": [str(c) for c in df.columns],
        "rows": rows,
    }
