from app.reporting.canonical import CanonicalAuditReport


def render_markdown(report: CanonicalAuditReport) -> str:
    """Render the CanonicalAuditReport into a complete technical Markdown document."""
    es = report.executive_summary
    ing = report.ingestion_audit
    dq = report.data_quality
    sr = report.statistical_relationships
    sem = report.semantic_intelligence
    comp = report.before_after_comparison
    ml = report.ml_validation
    rep = report.reproducibility_metadata

    lines = [
        f"# TabularOptima Technical Audit Report: {es['dataset_name']}",
        "",
        f"- **Report ID:** `{report.report_id}`",
        f"- **Generated At (UTC):** `{report.generated_at}`",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Dataset Name:** {es['dataset_name']}",
        f"- **Domain Context:** {es['domain_summary']}",
        f"- **Original Format:** `{es['original_format']}`",
        f"- **Original Dimensions:** {es['original_dimensions']}",
        f"- **Optimised Dimensions:** {es['optimised_dimensions']}",
        f"- **Target Column:** {es['target_column']}",
        f"- **Data Quality Findings:** {es['quality_findings_total']} (High severity: {es['high_severity_findings']})",
        f"- **Transformations Applied:** {es['transformations_applied']}",
        f"- **Semantic Analysis Status:** `{es['semantic_status']}`",
        "",
        "## 2. Ingestion Audit",
        "",
        f"- **Original Filename:** `{ing['original_filename']}`",
        f"- **Detected Format:** `{ing['detected_format']}`",
        f"- **Parser:** `{ing['parser']}`",
        f"- **Encoding:** `{ing.get('encoding') or 'N/A'}`",
        f"- **Delimiter:** `{repr(ing.get('delimiter')) if ing.get('delimiter') else 'N/A'}`",
        f"- **Header Detected:** `{ing['has_header']}` (Source: `{ing['header_source']}`)",
        f"- **Worksheet / ZIP Entry:** `{ing.get('worksheet') or ing.get('selected_zip_entry') or 'N/A'}`",
        f"- **Original File Preserved Immutable (v0):** `{ing['original_preserved_immutable']}`",
        "",
    ]

    if ing.get("import_warnings"):
        lines.append("**Import Warnings:**")
        for w in ing["import_warnings"]:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(
        [
            "## 3. Schema & Column Profiling",
            "",
            "| Original | Final Name | Data Type | Role | Missing | Unique | Statistical Summary | Interpretation | Confidence | Uncertainty |",
            "| --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for col in report.column_profiling:
        lines.append(
            f"| {col.original_name} | `{col.final_name}` | {col.data_type} | {col.feature_role or '—'} | "
            f"{col.missing_count} ({col.missing_pct}%) | {col.unique_count} | {col.statistical_summary} | "
            f"{col.semantic_interpretation or '—'} | {col.confidence or '—'} | {col.uncertainty_notes or '—'} |"
        )
    lines.append("")

    lines.extend(
        [
            "## 4. Data-Quality Analysis",
            "",
            f"- **Total Findings:** {dq['total_findings']} (High: {dq['high_severity_count']}, Medium: {dq['medium_severity_count']}, Low: {dq['low_severity_count']})",
            "",
        ]
    )
    for f in dq["findings"]:
        lines.append(
            f"- **[{f['severity'].upper()}] `{f['column_name']}` ({f['issue_type']})** "
            f"(confidence: {f['confidence']}): {f['description']} — *Action:* {f['recommended_action']}"
        )
    if dq.get("checks_with_no_issues"):
        lines.append("")
        lines.append("**Checks Passed (No Issues Detected):** " + ", ".join(dq["checks_with_no_issues"]))
    lines.append("")

    lines.extend(
        [
            "## 5. Statistical Relationship Analysis",
            "",
            f"- **Numerical Features Analysed:** {sr['numerical_columns_count']}",
            f"- **Redundancy Clusters:** {len(sr['redundancy_clusters'])}",
            f"- **Sampling Limitations:** {sr['sampling_limitations']}",
            "",
        ]
    )
    if sr["vif_scores"]:
        lines.append("### Variance Inflation Factor (VIF)")
        lines.append("| Feature | VIF | Risk |")
        lines.append("| --- | ---: | --- |")
        for v in sr["vif_scores"]:
            vif_str = "∞ (Collinear)" if v["is_infinite"] else str(v["vif"])
            lines.append(f"| `{v['feature']}` | {vif_str} | {v['multicollinearity_risk']} |")
        lines.append("")

    if sr["top_pairs"]:
        lines.append("### Top Statistical Pairs")
        lines.append("| Source | Target | Pearson | Spearman | Mutual Info | Type |")
        lines.append("| --- | --- | ---: | ---: | ---: | --- |")
        for p in sr["top_pairs"][:15]:
            lines.append(
                f"| `{p['source']}` | `{p['target']}` | {p.get('pearson') or '—'} | "
                f"{p.get('spearman') or '—'} | {p.get('mutual_information') or '—'} | {p['relationship_type']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 6. Semantic Intelligence",
            "",
            f"- **Status:** `{sem['status']}` (Model: `{sem['model_used']}`, Ollama Available: `{sem['ollama_available']}`)",
        ]
    )
    if sem.get("overall_domain_summary"):
        lines.append(f"- **Domain Summary:** {sem['overall_domain_summary']}")
    if sem.get("error_message"):
        lines.append(f"- **Error / Notice:** {sem['error_message']}")
    if sem.get("verified_hypotheses"):
        lines.append("")
        lines.append("### Relationship Hypotheses & Python Verification")
        for vh in sem["verified_hypotheses"]:
            h = vh["hypothesis"]
            lines.append(
                f"- `{h['source_feature']} <-> {h['related_feature']}` ({h['relationship_type']}, "
                f"LLM confidence: {round(h['llm_confidence'] * 100)}%) -> **[{vh['verification_status']} / {vh['distinction_category']}]** {vh['verification_summary']}"
            )
    lines.append("")

    lines.extend(["## 7. Recommendations", ""])
    if not report.recommendations:
        lines.append("No recommendations generated.")
    else:
        lines.append("| Feature | Category | Risk | Confidence | Approval | Execution | Rationale |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in report.recommendations:
            lines.append(
                f"| `{r['feature_name']}` | {r['decision_category']} | {r['risk_level']} | "
                f"{round(r['confidence_score'] * 100)}% ({r['confidence_band']}) | {r['status']} | "
                f"{r['execution_status']} | {r['explanation']} |"
            )
    lines.append("")

    lines.extend(["## 8. Optimisation & Transformation Lineage", ""])
    lines.append("### Dataset Versions")
    for v in report.optimisation_lineage["versions"]:
        lines.append(
            f"- **v{v['version_number']}** ({'Original Immutable' if v['is_original'] else 'Optimised'}): "
            f"{v['row_count']} rows × {v['column_count']} cols ({v['memory_usage_bytes']} bytes)"
        )
    lines.append("")
    lines.append("### Applied Transformations")
    if not report.optimisation_lineage["applied_transformations"]:
        lines.append("No transformations applied yet.")
    else:
        for t in report.optimisation_lineage["applied_transformations"]:
            lines.append(
                f"- **{t['transformation_type']}** on `{', '.join(t['affected_columns'])}` "
                f"(approval: `{t['approval_status']}`, execution: `{t['execution_status']}`, "
                f"affected_rows: `{t['affected_rows']}`, params: `{t['parameters']}`)"
            )
    lines.append("")

    lines.extend(
        [
            "## 9. Before-and-After Comparison",
            "",
            f"| Metric | Original (v{comp['original_version']}) | Optimised (v{comp['optimised_version']}) | Delta | Assessment |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for a in comp["assessments"]:
        lines.append(f"| {a['metric']} | {a['original']} | {a['optimised']} | {a['delta']:+d} | {a['assessment']} |")
    lines.append("")

    lines.extend(["## 10. Machine Learning Validation", ""])
    if not ml["available"]:
        lines.append(ml["note"])
    else:
        lines.append(f"- **Task Type:** {ml['task_type']} (`{ml['model_name']}`)")
        lines.append(f"- **Train / Test Split:** {ml['train_rows']} / {ml['test_rows']} (seed=42)")
        if ml.get("excluded_modelling_columns"):
            lines.append(f"- **Excluded Predictors (Preserved in CSV):** {', '.join(ml['excluded_modelling_columns'])}")
        lines.append(f"- **Original Metrics:** `{ml['original_metrics']}`")
        lines.append(f"- **Optimised Metrics:** `{ml['optimised_metrics']}`")
        lines.append(f"- **Note:** {ml['note']}")
    lines.append("")

    lines.extend(
        [
            "## 11. Reproducibility & System Metadata",
            "",
            f"- **Source File SHA-256:** `{rep.get('source_file_sha256') or 'N/A'}`",
            f"- **TabularOptima Version:** `{rep['tabularoptima_version']}`",
            f"- **Python Version:** `{rep['python_version']}`",
            f"- **Library Versions:** `{rep['library_versions']}`",
            f"- **Ollama Model:** `{rep['ollama_model']}`",
            f"- **Random Seed:** `{rep['random_seed']}`",
            "",
            "## 12. Limitations & Unresolved Issues",
            "",
        ]
    )
    for lim in report.limitations_and_issues:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)
