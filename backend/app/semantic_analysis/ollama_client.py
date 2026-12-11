import json
import logging
import re
from typing import Any

import httpx
from pydantic import ValidationError

from app.config import settings
from app.schemas.analysis import DatasetProfileResponse, RelationshipAnalysisResponse
from app.schemas.dataset import ColumnSchemaInfo
from app.schemas.semantic import SemanticAnalysisLLMOutput

logger = logging.getLogger(__name__)


def build_compact_metadata_context(
    profile: DatasetProfileResponse,
    schema_info: list[ColumnSchemaInfo],
    relationships: RelationshipAnalysisResponse | None,
    description: str | None,
    target_column: str | None,
) -> dict[str, Any]:
    """Build compact, privacy-conscious metadata for local LLM semantic reasoning."""
    sample_map = {c.name: c.sample_values[:3] for c in schema_info}

    columns_meta = []
    for col in profile.columns[:60]:
        entry: dict[str, Any] = {
            "name": col.name,
            "type": col.inferred_type,
            "unique_count": col.unique_count,
            "cardinality_ratio": col.cardinality_ratio,
            "missing_pct": col.missing_pct,
            "samples": [s[:30] for s in sample_map.get(col.name, [])],
            "top_values": col.top_values[:3],
        }
        if col.inferred_type == "numerical":
            entry["stats"] = {
                "min": col.min,
                "max": col.max,
                "mean": col.mean,
                "median": col.median,
                "distribution": col.distribution_hint,
            }
        flags = []
        if col.is_constant:
            flags.append("constant")
        if col.is_near_constant:
            flags.append("near_constant")
        if col.is_potential_identifier:
            flags.append("potential_identifier")
        if flags:
            entry["flags"] = flags
        columns_meta.append(entry)

    stat_findings = []
    if relationships:
        for p in relationships.mutual_info_pairs[:12]:
            stat_findings.append(
                {
                    "source": p.source,
                    "target": p.target,
                    "pearson": p.pearson,
                    "spearman": p.spearman,
                    "mutual_information": p.mutual_information,
                    "type": p.relationship_type,
                }
            )

    return {
        "row_count": profile.row_count,
        "column_count": profile.column_count,
        "target_column": target_column,
        "user_description": description,
        "columns": columns_meta,
        "top_statistical_pairs": stat_findings,
    }


def _extract_json_text(raw_text: str) -> str:
    """Strip Qwen3 <think> blocks or markdown fences and extract JSON object."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _build_prompt(metadata: dict[str, Any]) -> str:
    return (
        "You are a senior data scientist analyzing tabular dataset metadata.\n"
        "Infer semantic meanings, feature roles, and potential conceptual or mathematical relationships "
        "between columns using ONLY the metadata below.\n"
        "STRICT RULES:\n"
        "1. NEVER invent units, currencies (e.g. USD), geographical scales, or physical units (e.g. Celsius) "
        "unless explicitly stated in the column name, samples, or user_description. State 'unit/currency not specified' instead.\n"
        "2. Distinguish OBSERVED facts (in 'observed_evidence', citing exact type, unique_count, top_values, or stats) "
        "from INFERRED interpretation (in 'semantic_meaning').\n"
        "3. For near_constant columns (unique_count > 1), NEVER say 'always X'; report the dominant value and minority values from top_values.\n"
        "4. Do NOT assign 0.95 confidence to every column. Calibrate 'llm_confidence' honestly:\n"
        "   - 0.80-0.90 only when name + samples + stats are unambiguous.\n"
        "   - 0.50-0.75 when meaning is plausible but units, scale, or domain context are missing.\n"
        "   - Below 0.50 (with feature_role='unknown') when column name/values are generic or ambiguous.\n"
        "5. Always explain ambiguity or missing context in 'uncertainty_note' (null only if zero ambiguity).\n"
        "6. Propose relationship hypotheses for derived formulas, unit conversions, temporal links (e.g., date_of_birth & age), "
        "composite components (e.g., quantity, unit_price, total_amount), and duplicate/redundant pairs.\n"
        "7. Keep each text field concise (1 short sentence) so the full JSON fits cleanly without truncation.\n"
        "8. Return ONLY valid JSON matching the requested schema.\n\n"
        f"DATASET METADATA:\n{json.dumps(metadata, separators=(',', ':'))}"
    )


async def query_ollama_semantic(
    metadata: dict[str, Any],
) -> tuple[SemanticAnalysisLLMOutput | None, bool, str | None]:
    """
    Query local Ollama with strict Pydantic validation and 1 retry.
    Returns (parsed_output, ollama_available, error_message).
    """
    if not settings.ollama_enabled:
        return None, False, "Local Ollama integration is disabled in configuration."

    prompt = _build_prompt(metadata)
    schema = SemanticAnalysisLLMOutput.model_json_schema()

    payload = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": schema,
        "options": {
            "temperature": settings.ollama_temperature,
            "num_predict": 4096,
        },
    }

    last_error: str | None = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(
                base_url=settings.ollama_base_url,
                timeout=settings.ollama_request_timeout,
            ) as client:
                resp = await client.post("/api/generate", json=payload)
                resp.raise_for_status()
                raw_response = resp.json().get("response", "")
                json_str = _extract_json_text(raw_response)
                parsed = SemanticAnalysisLLMOutput.model_validate_json(json_str)
                return parsed, True, None
        except httpx.HTTPError as exc:
            err_detail = f"{type(exc).__name__}: {exc}"
            logger.warning("Ollama HTTP error on attempt %d: %s", attempt + 1, err_detail)
            return None, False, f"Local Ollama service unreachable or timed out ({err_detail})"
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = f"Malformed LLM JSON output: {exc}"
            logger.warning("Ollama structured output validation failed (attempt %d): %s", attempt + 1, exc)
            continue

    return None, True, last_error or "Failed to validate semantic LLM output."
