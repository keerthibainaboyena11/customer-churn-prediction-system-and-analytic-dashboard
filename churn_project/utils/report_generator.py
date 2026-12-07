"""
utils/report_generator.py
---------------------------
Generates downloadable PDF reports (single prediction summary or full
prediction-history summary) using reportlab.
"""

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle", fontSize=20, leading=24, spaceAfter=12, textColor=colors.HexColor("#1e3a8a")
        )
    )
    return styles


def generate_single_prediction_pdf(customer_info, result):
    """Build a PDF report for a single customer's churn prediction.
    Returns a BytesIO buffer ready to be sent to the client."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = _styles()
    elements = []

    elements.append(Paragraph("Customer Churn Prediction Report", styles["ReportTitle"]))
    elements.append(
        Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"])
    )
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Prediction Summary", styles["Heading2"]))
    summary_data = [
        ["Churn Prediction", result["prediction"]],
        ["Churn Probability", f"{result['probability'] * 100:.2f}%"],
        ["Risk Level", result["risk_level"]],
    ]
    summary_table = Table(summary_data, colWidths=[200, 250])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#dbeafe")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(summary_table)
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Customer Details", styles["Heading2"]))
    detail_rows = [[k, str(v)] for k, v in customer_info.items()]
    detail_table = Table([["Field", "Value"]] + detail_rows, colWidths=[200, 250])
    detail_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
            ]
        )
    )
    elements.append(detail_table)
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Retention Recommendations", styles["Heading2"]))
    for tip in result.get("recommendations", []):
        elements.append(Paragraph(f"&bull; {tip}", styles["Normal"]))

    doc.build(elements)
    buffer.seek(0)
    return buffer


def generate_history_summary_pdf(predictions, stats):
    """Build a PDF summarizing prediction history and dashboard stats."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = _styles()
    elements = []

    elements.append(Paragraph("Churn Prediction - History Report", styles["ReportTitle"]))
    elements.append(
        Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"])
    )
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Overview", styles["Heading2"]))
    overview_data = [[k, str(v)] for k, v in stats.items()]
    overview_table = Table(overview_data, colWidths=[220, 230])
    overview_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#dbeafe")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(overview_table)
    elements.append(Spacer(1, 20))

    elements.append(Paragraph("Recent Predictions", styles["Heading2"]))
    header = ["#", "Customer", "Prediction", "Probability", "Risk", "Date"]
    rows = [header]
    for i, p in enumerate(predictions[:40], start=1):
        rows.append(
            [
                str(i),
                p.get("customer_name") or "N/A",
                p.get("churn_prediction"),
                f"{float(p.get('probability', 0)) * 100:.1f}%",
                p.get("risk_level"),
                str(p.get("created_at"))[:16],
            ]
        )
    hist_table = Table(rows, colWidths=[25, 130, 70, 75, 55, 120])
    hist_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
            ]
        )
    )
    elements.append(hist_table)

    doc.build(elements)
    buffer.seek(0)
    return buffer
