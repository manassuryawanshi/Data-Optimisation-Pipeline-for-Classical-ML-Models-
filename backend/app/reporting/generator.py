from typing import Any

from app.schemas.optimisation import TransformationLogOut
from app.schemas.validation import DatasetComparison, DownstreamEvaluationResult


def generate_markdown_report(
    dataset_name: str,
    target_column: str | None,
    optimised_version_number: int,
    comparison: DatasetComparison,
    evaluation: DownstreamEvaluationResult,
    transformations: list[TransformationLogOut],
    quality_summary: dict[str, Any] | None = None,
    relationship_summary: dict[str, Any] | None = None,
    semantic_summary: dict[str, Any] | None = None,
    recommendations_summary: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a comprehensive Markdown analysis and optimisation report."""
    lines = [
        f"# Dataset Analysis & Optimisation Report: {dataset_name}",
        "",
        f"- **Original Version:** v0",
        f"- **Compared Version:** v{optimised_version_number}",
        f"- **Target Column:** {target_column or 'None (Unsupervised)'}",
        f"- **Applied Transformations:** {comparison.transformation_count}",
        "",
        "## 1. Original (v0) vs Optimised (v{0}) Comparison".format(optimised_version_number),
        "",
        "| Metric | Original (v0) | Optimised (v{0}) | Change |".format(optimised_version_number),
        "| --- | ---: | ---: | ---: |",
        f"| Rows | {comparison.original_rows} | {comparison.optimised_rows} | {comparison.optimised_rows - comparison.original_rows:+d} |",
        f"| Columns | {comparison.original_columns} | {comparison.optimised_columns} | {comparison.optimised_columns - comparison.original_columns:+d} |",
        f"| Missing Cells | {comparison.original_missing_cells} | {comparison.optimised_missing_cells} | -{comparison.missing_reduction_pct}% |",
        f"| Duplicate Rows | {comparison.original_duplicate_rows} | {comparison.optimised_duplicate_rows} | -{comparison.duplicate_reduction_pct}% |",
        f"| Memory (Bytes) | {comparison.original_memory_bytes} | {comparison.optimised_memory_bytes} | -{comparison.memory_reduction_pct}% |",
        "",
    ]

    if comparison.removed_columns:
        lines.append(f"**Removed Columns:** {', '.join(comparison.removed_columns)}")
        lines.append("")

    if quality_summary:
        lines.append("## 2. Data Quality Findings")
        lines.append("")
        lines.append(
            f"- Total findings: {quality_summary.get('total_findings', 0)} "
            f"(High: {quality_summary.get('high_severity_count', 0)}, "
            f"Medium: {quality_summary.get('medium_severity_count', 0)}, "
            f"Low: {quality_summary.get('low_severity_count', 0)})"
        )
        for f in quality_summary.get("findings", [])[:15]:
            lines.append(f"  - [{f.get('severity', '').upper()}] `{f.get('column_name')}` ({f.get('issue_type')}): {f.get('description')}")
        lines.append("")

    if relationship_summary:
        lines.append("## 3. Statistical Relationship Findings")
        lines.append("")
        clusters = relationship_summary.get("redundancy_clusters", [])
        lines.append(f"- Redundancy clusters detected: {len(clusters)}")
        for cl in clusters:
            lines.append(f"  - Cluster `{', '.join(cl.get('features', []))}` ({cl.get('reason')})")
        high_vif = [v for v in relationship_summary.get("vif_scores", []) if v.get("multicollinearity_risk") == "high"]
        if high_vif:
            lines.append(f"- High-VIF features: {', '.join(v['feature'] for v in high_vif)}")
        lines.append("")

    if semantic_summary:
        lines.append("## 4. Semantic Analysis (Local Ollama)")
        lines.append("")
        lines.append(f"- Status: `{semantic_summary.get('status')}` (Model: `{semantic_summary.get('model_used')}`)")
        if semantic_summary.get("overall_domain_summary"):
            lines.append(f"- Domain Summary: {semantic_summary['overall_domain_summary']}")
        for vh in semantic_summary.get("verified_hypotheses", []):
            h = vh.get("hypothesis", {})
            lines.append(
                f"  - `{h.get('source_feature')} <-> {h.get('related_feature')}` "
                f"[{vh.get('verification_status')} / {vh.get('distinction_category')}]: {vh.get('verification_summary')}"
            )
        lines.append("")

    if recommendations_summary is not None:
        lines.append("## 5. Recommendations & Decisions")
        lines.append("")
        if not recommendations_summary:
            lines.append("No recommendations generated yet.")
        else:
            for r in recommendations_summary:
                lines.append(
                    f"- [{r['decision_category']}] `{r['feature_name']}` — "
                    f"Approval: `{r['status']}`, Execution: `{r['execution_status']}` ({r['explanation']})"
                )
        lines.append("")

    lines.append("## 6. Applied Transformations & Lineage")
    lines.append("")
    if not transformations:
        lines.append("No transformations recorded.")
    else:
        for t in transformations:
            cols = ", ".join(t.affected_columns)
            lines.append(
                f"- **{t.transformation_type}** on `{cols}` "
                f"(approval: `{t.approval_status}`, execution: `{t.execution_status}`, "
                f"affected_rows: `{t.affected_rows}`, params: `{t.parameters}`)"
            )
    lines.append("")

    lines.append("## 7. Downstream Model Evaluation")
    lines.append("")
    if not evaluation.available:
        lines.append(evaluation.note)
    else:
        lines.append(f"- **Task:** {evaluation.task_type} ({evaluation.model_name})")
        lines.append(f"- **Split:** {evaluation.train_rows} train / {evaluation.test_rows} test rows")
        if evaluation.excluded_modelling_columns:
            lines.append(f"- **Excluded from ML training (preserved in CSV):** {', '.join(evaluation.excluded_modelling_columns)}")
        lines.append(f"- **Original Metrics:** `{evaluation.original_metrics.model_dump(exclude_none=True) if evaluation.original_metrics else {}}`")
        lines.append(f"- **Optimised Metrics:** `{evaluation.optimised_metrics.model_dump(exclude_none=True) if evaluation.optimised_metrics else {}}`")
        lines.append(f"- **Note:** {evaluation.note}")

    lines.extend(
        [
            "",
            "## 8. Limitations",
            "",
            "- Pairwise Mutual Information is capped at 30 eligible non-constant columns and 5,000 sampled rows.",
            "- Statistical correlation does not imply causation or automatic redundancy.",
            "- Downstream model metrics reflect the configured 80/20 split and do not guarantee generalisation across unseen distributions.",
            "",
        ]
    )
    return "\n".join(lines)
