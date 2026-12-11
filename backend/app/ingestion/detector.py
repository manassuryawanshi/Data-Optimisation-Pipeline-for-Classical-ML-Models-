import csv
import io
import re
import zipfile
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {
    ".csv",
    ".xlsx",
    ".xls",
    ".json",
    ".tsv",
    ".txt",
    ".data",
    ".arff",
    ".parquet",
    ".zip",
    ".dta",
    ".sav",
    ".sas7bdat",
}

COMMON_MISSING_MARKERS = ["?", "NA", "N/A", "null", "NULL", "None", "--", "NaN", "nan"]
_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def decode_text_with_fallback(content: bytes) -> tuple[str, str]:
    """Decode bytes using UTF-8, UTF-8-SIG, or Latin-1 fallback."""
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return content.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode file text with UTF-8 or Latin-1.")


def detect_format(filename: str, content: bytes) -> tuple[str, str]:
    """
    Detect dataset format using magic bytes, content inspection, and file extension.
    Returns (detected_format, detection_method).
    """
    ext = Path(filename).suffix.lower()
    head = content[:128]

    # Binary magic signatures
    if content[:4] == b"PAR1":
        return "parquet", "magic_bytes(PAR1)"
    if content[:4] in (b"$FL2", b"$FL3"):
        return "spss", "magic_bytes($FL2/$FL3)"
    if len(content) > 90 and (b"SAS" in content[80:100] or content[:4] == b"\x00\x00\x00\x00" and b"SASYZ" in content[:128]):
        return "sas", "magic_bytes(SAS)"
    if head.startswith(b"<stata_dta>") or ext == ".dta":
        if head.startswith(b"<stata_dta>") or content[:2] in (b"\x71\x01", b"\x6c\x00", b"\x72\x01", b"\x73\x01"):
            return "stata", "magic_bytes_or_ext(stata)"
        if ext == ".dta":
            return "stata", "extension(.dta)"
    if content[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "excel_xls", "magic_bytes(OLE2)"

    if content[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                names = set(zf.namelist())
                if "xl/workbook.xml" in names or ext == ".xlsx":
                    return "excel_xlsx", "zip_container(xl/workbook.xml)"
                return "zip", "magic_bytes(PK_ZIP)"
        except zipfile.BadZipFile:
            if ext == ".xlsx":
                return "excel_xlsx", "extension(.xlsx)"
            return "zip", "extension(.zip)"

    # Text-based formats
    if ext == ".parquet":
        return "parquet", "extension(.parquet)"
    if ext == ".sav":
        return "spss", "extension(.sav)"
    if ext == ".sas7bdat":
        return "sas", "extension(.sas7bdat)"

    try:
        text, _ = decode_text_with_fallback(content[:32768])
    except ValueError:
        return "unknown", "binary_unrecognized"

    stripped = text.lstrip()
    if ext == ".arff" or re.search(r"(?im)^\s*@relation\s+", stripped):
        return "arff", "content(@relation)"
    if ext == ".json" or stripped.startswith("{") or stripped.startswith("["):
        return "json", "content(json_bracket)" if stripped[:1] in ("{", "[") else "extension(.json)"
    if ext == ".tsv":
        return "tsv", "extension(.tsv)"
    if ext in (".txt", ".data"):
        return "delimited_text", f"extension({ext})"
    if ext == ".csv":
        return "csv", "extension(.csv)"

    return "delimited_text", "text_heuristic"


def detect_delimiter(text_sample: str, default_delim: str = ",") -> tuple[str, bool]:
    """
    Detect delimiter among comma, tab, semicolon, pipe, and whitespace.
    Returns (delimiter, is_ambiguous).
    """
    lines = [ln for ln in text_sample.splitlines()[:25] if ln.strip()]
    if not lines:
        return default_delim, True

    candidates = [",", "\t", ";", "|"]
    scores: dict[str, tuple[int, float]] = {}

    for delim in candidates:
        counts = [ln.count(delim) for ln in lines]
        min_c = min(counts)
        max_c = max(counts)
        if max_c > 0 and min_c == max_c:
            scores[delim] = (2, float(min_c))
        elif min_c > 0:
            scores[delim] = (1, sum(counts) / len(counts))

    if scores:
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_delim, best_score = ranked[0]
        ambiguous = len(ranked) > 1 and ranked[1][1][0] == best_score[0] and best_score[0] < 2
        return best_delim, ambiguous

    # Check whitespace-separated columns
    ws_counts = [len(ln.split()) - 1 for ln in lines]
    if min(ws_counts) > 0 and max(ws_counts) == min(ws_counts):
        return r"\s+", False

    try:
        dialect = csv.Sniffer().sniff("\n".join(lines[:10]), delimiters=",\t;|")
        return dialect.delimiter, False
    except csv.Error:
        return default_delim, True


def detect_header(lines: list[str], delimiter: str) -> tuple[bool, bool, str]:
    """
    Heuristically determine whether row 0 is a header.
    Returns (has_header, is_ambiguous, rationale).
    """
    if len(lines) < 2:
        return True, True, "Single row file; header presence is uncertain."

    def split_line(ln: str) -> list[str]:
        if delimiter == r"\s+":
            return ln.strip().split()
        return next(csv.reader([ln], delimiter=delimiter))

    row0 = [c.strip() for c in split_line(lines[0])]
    sample_rows = [[c.strip() for c in split_line(ln)] for ln in lines[1:15] if ln.strip()]
    if not sample_rows or not row0:
        return True, True, "Insufficient rows to verify header."

    # If row 0 contains any purely numeric value or '?' missing marker, very likely data!
    numeric_in_row0 = sum(1 for c in row0 if _NUMBER_RE.match(c))
    missing_in_row0 = sum(1 for c in row0 if c in ("?", "NA", "N/A", "null", ""))

    if numeric_in_row0 > 0 or missing_in_row0 > 0:
        return (
            False,
            False,
            f"Row 0 contains {numeric_in_row0} numeric values and {missing_in_row0} missing markers, indicating data rather than headers.",
        )

    # Check if all row0 tokens are non-numeric while data rows have numeric columns
    numeric_in_data = sum(
        1 for c in sample_rows[0] if _NUMBER_RE.match(c)
    )
    if numeric_in_data > 0 and numeric_in_row0 == 0:
        return True, False, "Row 0 contains text labels while subsequent rows contain numeric values."

    # All-string dataset: check if row0 values repeat in data rows (suggests data)
    row0_set = set(row0)
    if len(row0_set) < len(row0):
        return False, True, "Row 0 contains duplicate values, suggesting data rather than unique column names."

    return True, True, "All columns appear text-based; please confirm whether row 1 is a header."


def detect_missing_markers(text_sample: str, delimiter: str) -> list[str]:
    """Identify which standard missing-value markers appear in the text sample."""
    found: set[str] = set()
    for ln in text_sample.splitlines()[:100]:
        if not ln.strip():
            continue
        tokens = ln.strip().split() if delimiter == r"\s+" else [t.strip() for t in ln.split(delimiter)]
        for tok in tokens:
            if tok in COMMON_MISSING_MARKERS:
                found.add(tok)
    return sorted(found)
