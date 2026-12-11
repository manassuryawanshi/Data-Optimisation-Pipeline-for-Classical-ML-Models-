import io
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import arff

from app.config import settings
from app.ingestion.detector import (
    COMMON_MISSING_MARKERS,
    SUPPORTED_EXTENSIONS,
    decode_text_with_fallback,
    detect_delimiter,
    detect_header,
    detect_missing_markers,
)


class IngestionError(ValueError):
    """Raised when an uploaded dataset fails validation, security, or parsing."""


def normalize_columns(
    df: pd.DataFrame,
    custom_columns: list[str] | None = None,
    has_header: bool = True,
) -> tuple[pd.DataFrame, bool, list[str]]:
    """
    Normalize column names, apply user-supplied names for headerless files,
    or assign clearly labelled generic names (generated_col_1..N).
    Handles duplicate column names safely.
    Returns (normalized_df, generated_column_names, warnings).
    """
    warnings: list[str] = []
    generated = False
    n_cols = len(df.columns)

    if custom_columns is not None and len(custom_columns) > 0:
        if len(custom_columns) != n_cols:
            raise IngestionError(
                f"Provided {len(custom_columns)} column names, but dataset has {n_cols} columns."
            )
        raw_names = [c.strip() or f"generated_col_{i + 1}" for i, c in enumerate(custom_columns)]
    elif not has_header:
        generated = True
        raw_names = [f"generated_col_{i + 1}" for i in range(n_cols)]
        warnings.append(
            f"No header row detected; assigned generic column names (generated_col_1..generated_col_{n_cols})."
        )
    else:
        raw_names = [
            str(col).strip() if (str(col).strip() and not str(col).startswith("Unnamed:")) else f"generated_col_{i + 1}"
            for i, col in enumerate(df.columns)
        ]

    # Deduplicate column names cleanly (e.g. col, col_2)
    seen: dict[str, int] = {}
    unique_names: list[str] = []
    dup_found = False
    for name in raw_names:
        if name in seen:
            seen[name] += 1
            unique_names.append(f"{name}_{seen[name]}")
            dup_found = True
        else:
            seen[name] = 1
            unique_names.append(name)

    if dup_found:
        warnings.append("Duplicate column names were detected and disambiguated with numeric suffixes.")

    df = df.copy()
    df.columns = unique_names
    return df, generated, warnings


def parse_delimited_text(
    content: bytes,
    default_delim: str = ",",
    delimiter: str | None = None,
    has_header: bool | None = None,
    encoding: str | None = None,
    custom_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not content or not content.strip():
        raise IngestionError("Uploaded file is empty.")

    if encoding:
        try:
            text = content.decode(encoding)
            used_enc = encoding
        except UnicodeDecodeError as exc:
            raise IngestionError(f"Failed to decode file using '{encoding}': {exc}") from exc
    else:
        text, used_enc = decode_text_with_fallback(content)

    lines = [ln for ln in text.splitlines()[:30] if ln.strip()]
    if not lines:
        raise IngestionError("Uploaded file contains no readable rows.")

    if delimiter is None:
        used_delim, delim_ambiguous = detect_delimiter(text, default_delim=default_delim)
    else:
        used_delim, delim_ambiguous = delimiter, False

    if has_header is None:
        detected_header, header_ambiguous, header_rationale = detect_header(lines, used_delim)
    else:
        detected_header, header_ambiguous, header_rationale = has_header, False, "User-specified header setting."

    missing_markers = detect_missing_markers(text, used_delim)
    na_vals = list(set(COMMON_MISSING_MARKERS) | set(missing_markers))

    read_kwargs: dict[str, Any] = {
        "header": 0 if detected_header else None,
        "na_values": na_vals,
        "keep_default_na": True,
        "low_memory": False,
        "skipinitialspace": True,
    }
    if used_delim == r"\s+":
        read_kwargs["sep"] = r"\s+"
        read_kwargs["engine"] = "python"
    else:
        read_kwargs["sep"] = used_delim

    try:
        df = pd.read_csv(io.StringIO(text), **read_kwargs)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise IngestionError(f"Could not parse delimited text: {exc}") from exc

    if len(df.columns) == 0 or len(df) == 0:
        raise IngestionError("Parsed dataset contains zero rows or zero columns.")

    df, generated_cols, norm_warnings = normalize_columns(
        df, custom_columns=custom_columns, has_header=detected_header
    )

    warnings = list(norm_warnings)
    if delim_ambiguous:
        warnings.append("Delimiter detection was ambiguous; please confirm the selected delimiter.")
    if header_ambiguous:
        warnings.append(f"Header detection uncertain: {header_rationale}")

    meta = {
        "parser": "pandas.read_csv",
        "encoding": used_enc,
        "delimiter": used_delim,
        "has_header": detected_header,
        "header_rationale": header_rationale,
        "delimiter_ambiguous": delim_ambiguous,
        "header_ambiguous": header_ambiguous,
        "missing_markers_detected": missing_markers,
        "generated_column_names": generated_cols,
        "warnings": warnings,
    }
    return df, meta


def list_excel_sheets(content: bytes, fmt: str) -> list[str]:
    engine = "openpyxl" if fmt == "excel_xlsx" else "xlrd"
    try:
        xl = pd.ExcelFile(io.BytesIO(content), engine=engine)
        return list(xl.sheet_names)
    except ImportError as exc:
        raise IngestionError(f"Excel parser '{engine}' is not installed: {exc}") from exc
    except Exception as exc:
        raise IngestionError(f"Failed to read Excel workbook: {exc}") from exc


def parse_excel(
    content: bytes,
    fmt: str,
    sheet_name: str | None = None,
    has_header: bool | None = None,
    custom_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    engine = "openpyxl" if fmt == "excel_xlsx" else "xlrd"
    sheets = list_excel_sheets(content, fmt)
    if not sheets:
        raise IngestionError("Excel workbook contains no worksheets.")

    selected_sheet = sheet_name or sheets[0]
    if selected_sheet not in sheets:
        raise IngestionError(f"Worksheet '{selected_sheet}' not found. Available: {sheets}")

    use_header = True if has_header is None else has_header
    try:
        df = pd.read_excel(
            io.BytesIO(content),
            sheet_name=selected_sheet,
            header=0 if use_header else None,
            engine=engine,
        )
    except Exception as exc:
        raise IngestionError(f"Failed to parse Excel sheet '{selected_sheet}': {exc}") from exc

    # Drop completely empty rows/columns
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty or len(df.columns) == 0:
        raise IngestionError(f"Worksheet '{selected_sheet}' contains no non-empty tabular data.")

    df, generated_cols, warnings = normalize_columns(
        df, custom_columns=custom_columns, has_header=use_header
    )
    if len(sheets) > 1 and sheet_name is None:
        warnings.append(f"Workbook has {len(sheets)} worksheets; defaulted to '{selected_sheet}'.")

    return df, {
        "parser": f"pandas.read_excel({engine})",
        "available_sheets": sheets,
        "worksheet": selected_sheet,
        "has_header": use_header,
        "generated_column_names": generated_cols,
        "warnings": warnings,
    }


def parse_json_data(
    content: bytes,
    custom_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    text, used_enc = decode_text_with_fallback(content)
    stripped = text.strip()
    if not stripped:
        raise IngestionError("JSON file is empty.")

    warnings: list[str] = []
    strategy = "records"

    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        # Try NDJSON (line-delimited JSON)
        try:
            records = [json.loads(ln) for ln in stripped.splitlines() if ln.strip()]
            obj = records
            strategy = "ndjson"
        except json.JSONDecodeError as exc:
            raise IngestionError(f"Invalid JSON structure: {exc}") from exc

    if isinstance(obj, dict):
        # Look for a primary list-of-dicts key (e.g. {"data": [...], "meta": ...})
        list_keys = [k for k, v in obj.items() if isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict)]
        if len(list_keys) == 1:
            obj = obj[list_keys[0]]
            strategy = f"extracted_key({list_keys[0]})_and_json_normalize"
            warnings.append(f"Extracted tabular records from top-level key '{list_keys[0]}'.")
        elif all(isinstance(v, list) for v in obj.values()) and len(obj) > 0:
            df = pd.DataFrame(obj)
            strategy = "column_oriented_dict"
            obj = None
        else:
            raise IngestionError(
                "JSON object cannot be safely represented as a flat table (expected an array of records or a single records key)."
            )

    if obj is not None:
        if not isinstance(obj, list) or len(obj) == 0:
            raise IngestionError("JSON must contain a non-empty array of records.")
        if not all(isinstance(item, dict) for item in obj[:20]):
            raise IngestionError("JSON array elements must be objects/records to form a table.")
        has_nested = any(
            isinstance(v, (dict, list))
            for item in obj[:20]
            for v in item.values()
        )
        if has_nested:
            df = pd.json_normalize(obj, sep=".")
            strategy = "json_normalize(sep='.')"
            warnings.append("Nested JSON fields were flattened using dot notation (e.g. parent.child).")
        else:
            df = pd.DataFrame(obj)

    if df.empty or len(df.columns) == 0:
        raise IngestionError("JSON produced an empty table.")

    # Convert unhashable list/dict cell values to JSON strings so downstream pandas ops never crash
    for col in df.columns:
        if df[col].apply(lambda v: isinstance(v, (list, dict))).any():
            df[col] = df[col].apply(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
            warnings.append(f"Serialized nested list/object values in column '{col}' to JSON strings.")

    df, generated_cols, norm_warnings = normalize_columns(df, custom_columns=custom_columns, has_header=True)
    warnings.extend(norm_warnings)

    return df, {
        "parser": "json_normalize",
        "encoding": used_enc,
        "flattening_strategy": strategy,
        "has_header": True,
        "generated_column_names": generated_cols,
        "warnings": warnings,
    }


def parse_arff(
    content: bytes,
    custom_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    text, used_enc = decode_text_with_fallback(content)
    relation_match = re.search(r"(?im)^\s*@relation\s+([^\r\n]+)", text)
    relation_name = relation_match.group(1).strip().strip("'\"") if relation_match else None

    nominal_attrs: dict[str, list[str]] = {}
    for m in re.finditer(r"(?im)^\s*@attribute\s+([^\s{]+)\s+\{([^}]+)\}", text):
        attr_name = m.group(1).strip().strip("'\"")
        vals = [v.strip().strip("'\"") for v in m.group(2).split(",")]
        nominal_attrs[attr_name] = vals

    try:
        data, meta = arff.loadarff(io.StringIO(text))
    except Exception as exc:
        raise IngestionError(f"Failed to parse ARFF file: {exc}") from exc

    df = pd.DataFrame(data)
    if df.empty or len(df.columns) == 0:
        raise IngestionError("ARFF file contains no data rows.")

    # Decode byte strings produced by scipy.io.arff and normalize '?'
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda v: v.decode(used_enc, errors="replace") if isinstance(v, (bytes, bytearray)) else v
            )
            df[col] = df[col].replace({"?": np.nan, "b'?'": np.nan})

    df, generated_cols, warnings = normalize_columns(df, custom_columns=custom_columns, has_header=True)
    return df, {
        "parser": "scipy.io.arff.loadarff",
        "encoding": used_enc,
        "arff_relation": relation_name,
        "arff_nominal_attributes": nominal_attrs,
        "has_header": True,
        "generated_column_names": generated_cols,
        "warnings": warnings,
    }


def _parse_binary_via_tempfile(content: bytes, suffix: str, reader_fn) -> Any:
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        os.close(tmp_fd)
        Path(tmp_path).write_bytes(content)
        return reader_fn(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def parse_parquet(content: bytes, custom_columns: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        df = pd.read_parquet(io.BytesIO(content), engine="pyarrow")
    except ImportError as exc:
        raise IngestionError(f"Parquet parser (pyarrow) unavailable: {exc}") from exc
    except Exception as exc:
        raise IngestionError(f"Failed to parse Parquet file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise IngestionError("Parquet file contains zero rows or columns.")
    df, generated_cols, warnings = normalize_columns(df, custom_columns=custom_columns, has_header=True)
    return df, {
        "parser": "pandas.read_parquet(pyarrow)",
        "has_header": True,
        "generated_column_names": generated_cols,
        "warnings": warnings,
    }


def parse_stata(content: bytes, custom_columns: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        df = pd.read_stata(io.BytesIO(content))
    except Exception as exc:
        raise IngestionError(f"Failed to parse Stata (.dta) file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise IngestionError("Stata file contains zero rows or columns.")
    df, generated_cols, warnings = normalize_columns(df, custom_columns=custom_columns, has_header=True)
    return df, {
        "parser": "pandas.read_stata",
        "has_header": True,
        "generated_column_names": generated_cols,
        "warnings": warnings,
    }


def parse_spss(content: bytes, custom_columns: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        import pyreadstat
    except ImportError as exc:
        raise IngestionError(f"SPSS parser (pyreadstat) is not installed: {exc}") from exc

    try:
        df, meta = _parse_binary_via_tempfile(content, ".sav", pyreadstat.read_sav)
    except Exception as exc:
        raise IngestionError(f"Failed to parse SPSS (.sav) file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise IngestionError("SPSS file contains zero rows or columns.")
    df, generated_cols, warnings = normalize_columns(df, custom_columns=custom_columns, has_header=True)
    return df, {
        "parser": "pyreadstat.read_sav",
        "has_header": True,
        "generated_column_names": generated_cols,
        "warnings": warnings,
    }


def parse_sas(content: bytes, custom_columns: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        import pyreadstat
        df, _ = _parse_binary_via_tempfile(content, ".sas7bdat", pyreadstat.read_sas7bdat)
        parser_name = "pyreadstat.read_sas7bdat"
    except ImportError:
        try:
            df = pd.read_sas(io.BytesIO(content), format="sas7bdat")
            parser_name = "pandas.read_sas"
        except Exception as exc:
            raise IngestionError(f"Failed to parse SAS (.sas7bdat) file: {exc}") from exc
    except Exception as exc:
        raise IngestionError(f"Failed to parse SAS (.sas7bdat) file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise IngestionError("SAS file contains zero rows or columns.")
    df, generated_cols, warnings = normalize_columns(df, custom_columns=custom_columns, has_header=True)
    return df, {
        "parser": parser_name,
        "has_header": True,
        "generated_column_names": generated_cols,
        "warnings": warnings,
    }


def inspect_zip_archive(content: bytes) -> list[str]:
    """Validate ZIP security (no path traversal, no zip bombs) and list supported dataset entries."""
    max_uncompressed = settings.max_upload_mb * 2 * 1024 * 1024
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise IngestionError(f"Invalid or corrupt ZIP archive: {exc}") from exc

    supported_entries: list[str] = []
    total_uncompressed = 0

    with zf:
        for info in zf.infolist():
            name = info.filename
            # Reject path traversal or absolute paths
            if name.startswith("/") or ".." in Path(name).parts or "\\" in name:
                raise IngestionError(f"Unsafe ZIP entry path rejected: '{name}'.")
            if info.is_dir():
                continue
            total_uncompressed += info.file_size
            if info.file_size > max_uncompressed or total_uncompressed > max_uncompressed:
                raise IngestionError(
                    f"ZIP archive exceeds maximum allowed decompressed size ({settings.max_upload_mb * 2} MB)."
                )
            ext = Path(name).suffix.lower()
            if ext in SUPPORTED_EXTENSIONS and ext != ".zip":
                supported_entries.append(name)

    if not supported_entries:
        raise IngestionError("ZIP archive contains no supported dataset files.")
    return supported_entries


def extract_zip_entry(content: bytes, entry_name: str) -> bytes:
    """Safely extract a single validated entry from a ZIP archive in memory."""
    entries = inspect_zip_archive(content)
    if entry_name not in entries:
        raise IngestionError(f"ZIP entry '{entry_name}' not found among supported files: {entries}")
    max_uncompressed = settings.max_upload_mb * 2 * 1024 * 1024
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        data = zf.read(entry_name)
    if len(data) > max_uncompressed:
        raise IngestionError("Decompressed ZIP entry exceeds size limit.")
    return data
