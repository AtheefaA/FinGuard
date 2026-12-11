"""PDF credit-risk report for FinGuard (reportlab + matplotlib, no Streamlit)."""

from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape

import pandas as pd
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0B1030")
PURPLE = colors.HexColor("#7C3AED")
VIOLET_SOFT = colors.HexColor("#EDE9FE")
INK = colors.HexColor("#1E1B4B")
MUTED = colors.HexColor("#5B5F8F")
RISK_HEX = {"Low": "#10B981", "Medium": "#F59E0B", "High": "#F43F5E"}

STYLE_H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=INK, spaceAfter=4)
STYLE_H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=PURPLE, spaceBefore=14, spaceAfter=6)
STYLE_BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.5, leading=14, textColor=INK)
STYLE_SMALL = ParagraphStyle("small", fontName="Helvetica", fontSize=8, leading=11, textColor=MUTED)


def _png(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    return buffer.getvalue()


def _image(png_bytes, width_mm):
    from PIL import Image as PILImage

    with PILImage.open(BytesIO(png_bytes)) as img:
        ratio = img.height / img.width
    return Image(BytesIO(png_bytes), width=width_mm * mm, height=width_mm * mm * ratio)


def probability_chart(probability, threshold):
    low = threshold / 2
    fig = Figure(figsize=(7.4, 1.5), facecolor="white")
    ax = fig.subplots()
    ax.barh([0], [low], color="#A7F3D0", height=0.55)
    ax.barh([0], [threshold - low], left=low, color="#FDE68A", height=0.55)
    ax.barh([0], [max(1 - threshold, 0)], left=threshold, color="#FECDD3", height=0.55)
    ax.plot([probability, probability], [-0.45, 0.45], color="#4C1D95", linewidth=3.2)
    ax.annotate(
        f"{probability:.1%}",
        (probability, 0.47),
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color="#4C1D95",
    )
    ax.text(low / 2, 0, "Low", ha="center", va="center", fontsize=8, color="#065F46")
    ax.text((low + threshold) / 2, 0, "Medium", ha="center", va="center", fontsize=8, color="#92400E")
    ax.text((threshold + 1) / 2, 0, "High", ha="center", va="center", fontsize=8, color="#9F1239")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, 0.95)
    ax.set_yticks([])
    ax.set_xticks([0, low, threshold, 1])
    ax.set_xticklabels(["0%", f"{low:.0%}", f"Threshold {threshold:.0%}", "100%"], fontsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    return _png(fig)


def contribution_chart(contributions, top_n=10):
    ordered = contributions.reindex(
        contributions["SHAP Contribution"].abs().sort_values(ascending=False).index
    ).head(top_n)
    ordered = ordered.iloc[::-1]
    labels = [
        f"{row.Feature} = {row['Customer Value']:,.4g}" for _, row in ordered.iterrows()
    ]
    values = ordered["SHAP Contribution"].to_numpy()
    bar_colors = ["#F43F5E" if v > 0 else "#10B981" for v in values]

    fig = Figure(figsize=(7.4, 0.42 * len(values) + 1.0), facecolor="white")
    ax = fig.subplots()
    ax.barh(labels, values, color=bar_colors, height=0.62)
    ax.axvline(0, color="#9CA3AF", linewidth=0.8)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("SHAP contribution to the model output (red raises risk, green lowers it)", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return _png(fig)


def _table(rows, col_widths, header=True, zebra=True):
    table = Table(rows, colWidths=[w * mm for w in col_widths], repeatRows=1 if header else 0)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#DDD6FE")),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    if zebra:
        for index in range(1 if header else 0, len(rows)):
            if index % 2 == 0:
                style.append(("BACKGROUND", (0, index), (-1, index), VIOLET_SOFT))
    table.setStyle(TableStyle(style))
    return table


def _page_decor(canvas, doc):
    width, height = A4
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, height - 22 * mm, width, 22 * mm, stroke=0, fill=1)
    canvas.setFillColor(PURPLE)
    canvas.rect(0, height - 23.2 * mm, width, 1.2 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 15)
    canvas.drawString(18 * mm, height - 14 * mm, "FinGuard")
    canvas.setFont("Helvetica", 9)
    canvas.drawRightString(width - 18 * mm, height - 14 * mm, "Credit Risk Prediction Report")
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(18 * mm, 10 * mm, "Educational and analytical prototype. Not a lending decision.")
    canvas.drawRightString(width - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_prediction_report(
    *,
    reference,
    created_at,
    probability,
    threshold,
    risk_level,
    predicted_class,
    inputs,
    contributions=None,
    base_value=None,
    model_name="Random Forest",
    feature_labels=None,
):
    """Return PDF bytes. contributions: DataFrame[Feature, Customer Value, SHAP Contribution]."""
    feature_labels = feature_labels or {}
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=30 * mm,
        bottomMargin=18 * mm,
        title="FinGuard Credit Risk Report",
        author="FinGuard",
    )
    usable = 174  # mm
    story = []

    if isinstance(created_at, datetime):
        stamp = created_at.strftime("%d %b %Y, %H:%M")
    else:
        stamp = str(created_at)

    story.append(Paragraph("Customer credit risk assessment", STYLE_H1))
    story.append(
        Paragraph(
            f"Reference: <b>{escape(reference) if reference else 'Not provided'}</b> &nbsp;|&nbsp; Generated {escape(stamp)}",
            STYLE_SMALL,
        )
    )
    story.append(Spacer(1, 8))

    risk_color = RISK_HEX.get(risk_level, "#7C3AED")
    verdict = (
        "at or above the decision threshold and flagged as potential serious delinquency"
        if predicted_class == 1
        else "below the decision threshold"
    )
    summary_rows = [
        ["Default probability", f"{probability:.2%}"],
        ["Decision threshold", f"{threshold:.0%}"],
        ["Predicted class", f"{predicted_class} ({'high risk' if predicted_class == 1 else 'below threshold'})"],
        ["Risk band", Paragraph(f'<font color="{risk_color}"><b>{escape(risk_level)} risk</b></font>', STYLE_BODY)],
        ["Model", model_name],
    ]
    story.append(_table(summary_rows, [55, 119], header=False))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            f"The model estimates a {probability:.2%} probability of serious delinquency within two years. "
            f"This is {verdict}.",
            STYLE_BODY,
        )
    )
    story.append(Spacer(1, 6))
    story.append(_image(probability_chart(probability, threshold), usable))

    story.append(Paragraph("Customer inputs", STYLE_H2))
    input_rows = [["Feature", "Value"]] + [
        [feature_labels.get(name, name), f"{float(value):,.4g}"] for name, value in inputs.items()
    ]
    story.append(_table(input_rows, [100, 74]))

    if contributions is not None and not contributions.empty:
        story.append(Paragraph("Why this score: SHAP explanation", STYLE_H2))
        intro = (
            "SHAP values show how much each feature moved this prediction away from the model's average output"
            + (f" ({base_value:.4f})" if base_value is not None else "")
            + ". Red bars raise the output; green bars lower it."
        )
        story.append(Paragraph(intro, STYLE_BODY))
        story.append(Spacer(1, 6))
        story.append(_image(contribution_chart(contributions), usable))

        top = contributions.reindex(
            contributions["SHAP Contribution"].abs().sort_values(ascending=False).index
        ).head(10)
        table_rows = [["Feature", "Customer value", "SHAP contribution", "Effect"]]
        for _, row in top.iterrows():
            effect = (
                "Raises output" if row["SHAP Contribution"] > 0
                else "Lowers output" if row["SHAP Contribution"] < 0
                else "None"
            )
            table_rows.append(
                [
                    feature_labels.get(row["Feature"], row["Feature"]),
                    f"{row['Customer Value']:,.4g}",
                    f"{row['SHAP Contribution']:+.4f}",
                    effect,
                ]
            )
        story.append(KeepTogether([Spacer(1, 6), _table(table_rows, [66, 34, 38, 36])]))

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "The probability is a model estimate, not a guarantee of future repayment. "
            "FinGuard is an educational and analytical prototype and must not be the sole basis for lending decisions.",
            STYLE_SMALL,
        )
    )

    doc.build(story, onFirstPage=_page_decor, onLaterPages=_page_decor)
    return buffer.getvalue()
