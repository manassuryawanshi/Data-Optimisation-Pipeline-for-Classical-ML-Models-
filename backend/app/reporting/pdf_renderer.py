import io
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from app.reporting.canonical import CanonicalAuditReport


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    safe = str(text if text is not None else "—")
    safe = safe.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(safe, style)


def _styled_table(
    headers: list[str],
    rows: list[list[Any]],
    col_widths: list[float],
    cell_style: ParagraphStyle,
    header_style: ParagraphStyle,
) -> Table:
    data = [[_p(h, header_style) for h in headers]]
    for r in rows:
        data.append([_p(c, cell_style) for c in r])

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def render_pdf(report: CanonicalAuditReport) -> bytes:
    """Render the CanonicalAuditReport into a multi-page branded PDF with landscape wide tables."""
    buf = io.BytesIO()
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontSize=22, leading=28, textColor=colors.HexColor("#0f172a")
    )
    h1_style = ParagraphStyle(
        "H1Custom", parent=styles["Heading1"], fontSize=14, leading=18, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#0f172a")
    )
    body_style = ParagraphStyle(
        "BodyCustom", parent=styles["Normal"], fontSize=9.5, leading=13, textColor=colors.HexColor("#1e293b")
    )
    cell_style = ParagraphStyle(
        "CellCustom", parent=styles["Normal"], fontSize=7.5, leading=10, textColor=colors.HexColor("#1e293b")
    )
    header_cell_style = ParagraphStyle(
        "HeaderCellCustom", parent=styles["Normal"], fontSize=7.5, leading=10, textColor=colors.white, fontName="Helvetica-Bold"
    )

    def _draw_header_footer(canvas, doc_obj):
        canvas.saveState()
        w, h = doc_obj.pagesize
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(15 * mm, h - 10 * mm, f"TabularOptima Audit Report | {report.executive_summary['dataset_name']}")
        canvas.drawRightString(w - 15 * mm, h - 10 * mm, f"Report ID: {report.report_id}")
        canvas.drawString(15 * mm, 10 * mm, f"Generated: {report.generated_at}")
        canvas.drawRightString(w - 15 * mm, 10 * mm, f"Page {canvas.getPageNumber()}")
        canvas.restoreState()

    portrait_frame = Frame(15 * mm, 16 * mm, A4[0] - 30 * mm, A4[1] - 30 * mm, id="portrait_frame")
    landscape_size = landscape(A4)
    landscape_frame = Frame(15 * mm, 16 * mm, landscape_size[0] - 30 * mm, landscape_size[1] - 30 * mm, id="landscape_frame")

    doc = BaseDocTemplate(
        buf,
        pagesize=A4,
        pageTemplates=[
            PageTemplate(id="Portrait", frames=[portrait_frame], onPage=_draw_header_footer),
            PageTemplate(id="Landscape", frames=[landscape_frame], onPage=_draw_header_footer, pagesize=landscape_size),
        ],
    )

    story: list[Any] = []
    es = report.executive_summary
    ing = report.ingestion_audit
    dq = report.data_quality
    sr = report.statistical_relationships
    sem = report.semantic_intelligence
    comp = report.before_after_comparison
    ml = report.ml_validation
    rep = report.reproducibility_metadata

    # Title Page
    story.append(Spacer(1, 25 * mm))
    story.append(Paragraph("TabularOptima", title_style))
    story.append(Paragraph("Technical Dataset Analysis &amp; Optimisation Audit Report", styles["Heading2"]))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph(f"<b>Dataset:</b> {es['dataset_name']}", body_style))
    story.append(Paragraph(f"<b>Report ID:</b> {report.report_id}", body_style))
    story.append(Paragraph(f"<b>Generated At (UTC):</b> {report.generated_at}", body_style))
    story.append(Paragraph(f"<b>Source SHA-256:</b> {rep.get('source_file_sha256') or 'N/A'}", body_style))
    story.append(Spacer(1, 10 * mm))

    # Table of Contents
    story.append(Paragraph("Table of Contents", h1_style))
    toc_items = [
        "1. Executive Summary",
        "2. Ingestion Audit",
        "3. Schema & Column Profiling (Landscape)",
        "4. Data-Quality Analysis",
        "5. Statistical Relationship Analysis",
        "6. Semantic Intelligence",
        "7. Recommendations (Landscape)",
        "8. Optimisation & Transformation Lineage",
        "9. Before-and-After Comparison",
        "10. Machine Learning Validation",
        "11. Reproducibility & System Metadata",
        "12. Limitations & Unresolved Issues",
    ]
    for item in toc_items:
        story.append(Paragraph(item, body_style))
    story.append(PageBreak())

    # Section 1 & 2
    story.append(Paragraph("1. Executive Summary", h1_style))
    exec_rows = [[k.replace("_", " ").title(), str(v)] for k, v in es.items()]
    story.append(_styled_table(["Field", "Value"], exec_rows, [60 * mm, 115 * mm], cell_style, header_cell_style))
    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph("2. Ingestion Audit", h1_style))
    ing_rows = [
        ["Original Filename", ing["original_filename"]],
        ["Detected Format", ing["detected_format"]],
        ["Parser", ing["parser"]],
        ["Encoding", ing.get("encoding") or "N/A"],
        ["Delimiter", repr(ing.get("delimiter")) if ing.get("delimiter") else "N/A"],
        ["Header Detected / Source", f"{ing['has_header']} ({ing['header_source']})"],
        ["Worksheet / ZIP Entry", ing.get("worksheet") or ing.get("selected_zip_entry") or "N/A"],
        ["Original Preserved (v0)", str(ing["original_preserved_immutable"])],
    ]
    story.append(_styled_table(["Property", "Value"], ing_rows, [60 * mm, 115 * mm], cell_style, header_cell_style))

    # Section 3 (Landscape for wide table)
    story.append(NextPageTemplate("Landscape"))
    story.append(PageBreak())
    story.append(Paragraph("3. Schema &amp; Column Profiling (All Columns)", h1_style))
    col_headers = ["Original", "Final", "Type", "Role", "Missing", "Unique", "Stats", "Interpretation", "Confidence"]
    col_rows = [
        [
            c.original_name,
            c.final_name,
            c.data_type,
            c.feature_role or "—",
            f"{c.missing_count} ({c.missing_pct}%)",
            str(c.unique_count),
            c.statistical_summary,
            c.semantic_interpretation or "—",
            c.confidence or "—",
        ]
        for c in report.column_profiling
    ]
    story.append(
        _styled_table(
            col_headers,
            col_rows,
            [22 * mm, 28 * mm, 28 * mm, 22 * mm, 22 * mm, 16 * mm, 48 * mm, 56 * mm, 22 * mm],
            cell_style,
            header_cell_style,
        )
    )

    # Back to Portrait for Sections 4, 5, 6
    story.append(NextPageTemplate("Portrait"))
    story.append(PageBreak())
    story.append(Paragraph("4. Data-Quality Analysis", h1_style))
    story.append(
        Paragraph(
            f"Total findings: {dq['total_findings']} (High: {dq['high_severity_count']}, Medium: {dq['medium_severity_count']}, Low: {dq['low_severity_count']})",
            body_style,
        )
    )
    if dq["findings"]:
        dq_rows = [
            [f["severity"].upper(), f["column_name"], f["issue_type"], f["description"], f["recommended_action"]]
            for f in dq["findings"]
        ]
        story.append(
            _styled_table(
                ["Severity", "Column", "Issue", "Description", "Recommended Action"],
                dq_rows,
                [18 * mm, 28 * mm, 30 * mm, 52 * mm, 50 * mm],
                cell_style,
                header_cell_style,
            )
        )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("5. Statistical Relationship Analysis", h1_style))
    story.append(Paragraph(sr["sampling_limitations"], body_style))
    if sr["vif_scores"]:
        vif_rows = [
            [v["feature"], "∞ (Collinear)" if v["is_infinite"] else str(v["vif"]), v["multicollinearity_risk"]]
            for v in sr["vif_scores"]
        ]
        story.append(_styled_table(["Feature", "VIF", "Risk"], vif_rows, [80 * mm, 45 * mm, 50 * mm], cell_style, header_cell_style))
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("6. Semantic Intelligence", h1_style))
    story.append(
        Paragraph(
            f"Status: {sem['status']} | Model: {sem['model_used']} | Ollama Available: {sem['ollama_available']}",
            body_style,
        )
    )
    if sem.get("overall_domain_summary"):
        story.append(Paragraph(f"Domain Summary: {sem['overall_domain_summary']}", body_style))

    # Section 7 (Landscape for Recommendations)
    story.append(NextPageTemplate("Landscape"))
    story.append(PageBreak())
    story.append(Paragraph("7. Recommendations", h1_style))
    if report.recommendations:
        rec_rows = [
            [
                r["feature_name"],
                r["decision_category"],
                r["risk_level"],
                f"{round(r['confidence_score'] * 100)}%",
                r["status"],
                r["execution_status"],
                r["explanation"],
            ]
            for r in report.recommendations
        ]
        story.append(
            _styled_table(
                ["Feature", "Category", "Risk", "Conf.", "Approval", "Execution", "Explanation"],
                rec_rows,
                [34 * mm, 24 * mm, 18 * mm, 18 * mm, 24 * mm, 24 * mm, 122 * mm],
                cell_style,
                header_cell_style,
            )
        )
    else:
        story.append(Paragraph("No recommendations generated.", body_style))

    # Back to Portrait for Sections 8-12
    story.append(NextPageTemplate("Portrait"))
    story.append(PageBreak())
    story.append(Paragraph("8. Optimisation &amp; Transformation Lineage", h1_style))
    if report.optimisation_lineage["applied_transformations"]:
        t_rows = [
            [
                t["transformation_type"],
                ", ".join(t["affected_columns"]),
                str(t["affected_rows"]),
                t["approval_status"],
                t["execution_status"],
                str(t["parameters"]),
            ]
            for t in report.optimisation_lineage["applied_transformations"]
        ]
        story.append(
            _styled_table(
                ["Transformation", "Columns", "Rows", "Approval", "Exec", "Parameters"],
                t_rows,
                [35 * mm, 32 * mm, 16 * mm, 20 * mm, 20 * mm, 55 * mm],
                cell_style,
                header_cell_style,
            )
        )
    else:
        story.append(Paragraph("No transformations applied yet.", body_style))
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("9. Before-and-After Comparison", h1_style))
    comp_rows = [
        [a["metric"], str(a["original"]), str(a["optimised"]), f"{a['delta']:+d}", a["assessment"]]
        for a in comp["assessments"]
    ]
    story.append(
        _styled_table(
            ["Metric", f"Original (v{comp['original_version']})", f"Optimised (v{comp['optimised_version']})", "Delta", "Assessment"],
            comp_rows,
            [45 * mm, 35 * mm, 35 * mm, 30 * mm, 33 * mm],
            cell_style,
            header_cell_style,
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("10. Machine Learning Validation", h1_style))
    if not ml["available"]:
        story.append(Paragraph(ml["note"], body_style))
    else:
        story.append(Paragraph(f"Task: {ml['task_type']} ({ml['model_name']}) | Split: {ml['train_rows']}/{ml['test_rows']}", body_style))
        story.append(Paragraph(f"Original Metrics: {ml['original_metrics']}", body_style))
        story.append(Paragraph(f"Optimised Metrics: {ml['optimised_metrics']}", body_style))
        story.append(Paragraph(ml["note"], body_style))
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("11. Reproducibility &amp; System Metadata", h1_style))
    story.append(
        Paragraph(
            f"TabularOptima {rep['tabularoptima_version']} | Python {rep['python_version']} | "
            f"Ollama {rep['ollama_model']} | Seed {rep['random_seed']}",
            body_style,
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("12. Limitations &amp; Unresolved Issues", h1_style))
    for lim in report.limitations_and_issues:
        story.append(Paragraph(f"• {lim}", body_style))

    doc.build(story)
    return buf.getvalue()
