import json
import logging
import re
from typing import Any

import httpx
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from app.config import settings
from app.ingestion.loader import infer_column_type

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class HeaderSuggestion(BaseModel):
    original_label: str
    suggested_name: str
    confidence: str  # high, medium, low
    evidence: str
    source: str  # original, user_supplied, system_inferred
    sample_values: list[str] = Field(default_factory=list)


class _LLMColumnName(BaseModel):
    column_index: int
    suggested_name: str
    confidence: str  # high, medium, low
    evidence: str


class _LLMHeaderOutput(BaseModel):
    suggestions: list[_LLMColumnName] = Field(default_factory=list)


def _sanitize_col_name(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip().lower()).strip("_")
    return cleaned if cleaned else fallback


def _deterministic_infer_column(idx: int, series: pd.Series) -> HeaderSuggestion:
    """Infer a cautious, evidence-backed header from values and distributions."""
    inferred_type = infer_column_type(series)
    non_null = series.dropna()
    samples = [str(v)[:40] for v in non_null.head(3).tolist()]
    n_unique = int(non_null.nunique())
    n_total = int(len(non_null))
    orig_label = f"Column {idx + 1}"
    neutral = f"column_{idx + 1}"

    if n_total == 0:
        return HeaderSuggestion(
            original_label=orig_label,
            suggested_name=neutral,
            confidence="low",
            evidence="Column contains only missing values; neutral identifier assigned.",
            source="system_inferred",
            sample_values=[],
        )

    str_vals = non_null.astype(str).str.strip()
    lowered = set(str_vals.str.lower().head(200).unique().tolist())

    # Gender pattern
    if lowered.issubset({"male", "female", "m", "f", "other", "non-binary"}) and len(lowered) >= 2:
        return HeaderSuggestion(
            original_label=orig_label,
            suggested_name="gender",
            confidence="high",
            evidence=f"Categorical values {sorted(lowered)} match standard gender labels.",
            source="system_inferred",
            sample_values=samples,
        )

    # Email pattern
    if str_vals.head(20).apply(lambda s: bool(_EMAIL_RE.match(s))).mean() >= 0.8:
        return HeaderSuggestion(
            original_label=orig_label,
            suggested_name="email",
            confidence="high",
            evidence=">=80% of sampled values match email address syntax.",
            source="system_inferred",
            sample_values=samples,
        )

    # Datetime pattern
    if inferred_type == "datetime":
        return HeaderSuggestion(
            original_label=orig_label,
            suggested_name=f"date_col_{idx + 1}",
            confidence="medium",
            evidence="Values parse consistently as calendar dates/timestamps.",
            source="system_inferred",
            sample_values=samples,
        )

    # Numerical patterns
    if inferred_type == "numerical":
        num = pd.to_numeric(non_null, errors="coerce").dropna()
        if len(num) > 0:
            vmin, vmax = float(num.min()), float(num.max())
            is_int = bool((num % 1 == 0).all())
            uniqueness = n_unique / max(n_total, 1)

            if is_int and uniqueness >= 0.98 and (num.is_monotonic_increasing or num.is_monotonic_decreasing):
                return HeaderSuggestion(
                    original_label=orig_label,
                    suggested_name="record_id",
                    confidence="medium",
                    evidence=f"Monotonic unique integer sequence ({n_unique}/{n_total} unique).",
                    source="system_inferred",
                    sample_values=samples,
                )

            if is_int and 15 <= vmin and vmax <= 105 and n_unique >= 8:
                return HeaderSuggestion(
                    original_label=orig_label,
                    suggested_name="age_or_count",
                    confidence="medium",
                    evidence=f"Integer values bounded in [{int(vmin)}, {int(vmax)}] with {n_unique} distinct values.",
                    source="system_inferred",
                    sample_values=samples,
                )

            return HeaderSuggestion(
                original_label=orig_label,
                suggested_name=f"numeric_{idx + 1}",
                confidence="low",
                evidence=f"Numerical feature (range [{round(vmin, 2)}, {round(vmax, 2)}]); domain meaning not deterministically certain.",
                source="system_inferred",
                sample_values=samples,
            )

    if inferred_type == "boolean":
        return HeaderSuggestion(
            original_label=orig_label,
            suggested_name=f"flag_{idx + 1}",
            confidence="low",
            evidence=f"Binary/boolean values {sorted(lowered)[:4]}; specific domain meaning unconfirmed.",
            source="system_inferred",
            sample_values=samples,
        )

    return HeaderSuggestion(
        original_label=orig_label,
        suggested_name=neutral,
        confidence="low",
        evidence=f"Inferred type '{inferred_type}' with {n_unique} unique values; neutral name assigned to avoid misleading labels.",
        source="system_inferred",
        sample_values=samples,
    )


def _try_llm_header_refinement(
    df: pd.DataFrame,
    det_suggestions: list[HeaderSuggestion],
) -> list[HeaderSuggestion]:
    """Refine header suggestions using local Ollama (qwen3:4b) with deterministic fallback."""
    if not settings.ollama_enabled or len(df.columns) > 30:
        return det_suggestions

    compact_cols = []
    for i, col in enumerate(df.columns):
        s = df[col]
        inf_type = infer_column_type(s)
        non_null = s.dropna()
        entry: dict[str, Any] = {
            "column_index": i,
            "inferred_type": inf_type,
            "unique_count": int(non_null.nunique()),
            "samples": [str(v)[:35] for v in non_null.head(6).tolist()],
        }
        if inf_type == "numerical":
            num = pd.to_numeric(non_null, errors="coerce").dropna()
            if len(num) > 0:
                entry["min"] = round(float(num.min()), 2)
                entry["max"] = round(float(num.max()), 2)
                entry["is_integer"] = bool((num % 1 == 0).all())
        compact_cols.append(entry)

    prompt = (
        "You are a data engineer naming columns for a headerless tabular dataset.\n"
        "Infer a concise snake_case column name for EVERY column_index using the samples, types, and ranges below.\n"
        "Rules:\n"
        "- Use cross-column context (e.g. integers 18-90 alongside gender/city are likely 'age'; large periodic amounts alongside age/city may be 'income' or 'salary' with confidence='medium').\n"
        "- NEVER invent currencies (e.g. usd, inr) or physical units (e.g. celsius, kg) unless explicitly present in the values.\n"
        "- Only use neutral names like column_1 or numeric_1 with confidence='low' if the values have no recognizable pattern.\n"
        "- Return ONLY valid JSON matching the schema.\n\n"
        f"COLUMNS:\n{json.dumps(compact_cols, separators=(',', ':'))}"
    )

    timeout_sec = min(float(settings.ollama_request_timeout), 90.0)
    try:
        with httpx.Client(base_url=settings.ollama_base_url, timeout=timeout_sec) as client:
            resp = client.post(
                "/api/generate",
                json={
                    "model": settings.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "think": False,
                    "format": _LLMHeaderOutput.model_json_schema(),
                    "options": {"temperature": 0.1, "num_predict": 2000},
                },
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "")
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end > start:
                parsed = _LLMHeaderOutput.model_validate_json(raw[start : end + 1])
                by_idx = {item.column_index: item for item in parsed.suggestions}
                refined: list[HeaderSuggestion] = []
                for i, base in enumerate(det_suggestions):
                    llm_item = by_idx.get(i)
                    if llm_item and llm_item.suggested_name.strip():
                        clean_name = _sanitize_col_name(llm_item.suggested_name, base.suggested_name)
                        conf = llm_item.confidence.lower() if llm_item.confidence.lower() in ("high", "medium", "low") else base.confidence
                        refined.append(
                            HeaderSuggestion(
                                original_label=base.original_label,
                                suggested_name=clean_name,
                                confidence=conf,
                                evidence=f"[Ollama {settings.ollama_model}] {llm_item.evidence}",
                                source="system_inferred",
                                sample_values=base.sample_values,
                            )
                        )
                    else:
                        refined.append(base)
                return refined
    except (httpx.HTTPError, ValidationError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("LLM header refinement failed (using deterministic fallback): %s", exc)

    return det_suggestions


def infer_headers_for_dataframe(
    df: pd.DataFrame,
    use_llm: bool = True,
) -> list[HeaderSuggestion]:
    """Infer column names, confidence, and evidence for a headerless DataFrame."""
    det = [_deterministic_infer_column(i, df[col]) for i, col in enumerate(df.columns)]
    if use_llm:
        det = _try_llm_header_refinement(df, det)

    # Deduplicate suggested names cleanly
    seen: dict[str, int] = {}
    for item in det:
        name = item.suggested_name
        if name in seen:
            seen[name] += 1
            item.suggested_name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
    return det
