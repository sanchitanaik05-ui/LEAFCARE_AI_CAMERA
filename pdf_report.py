from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
    HRFlowable,
    KeepInFrame
)


# ==========================================
# COLOUR THEME
# ==========================================

BLACK = colors.HexColor("#080D0A")
DARK_CARD = colors.HexColor("#111C16")
GREEN = colors.HexColor("#39FF88")
LIGHT_GREEN = colors.HexColor("#A5FFC5")
WHITE = colors.HexColor("#F1FFF5")
GREY = colors.HexColor("#B8C7BD")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def safe_text(value):
    if value is None:
        return "Not available"
    return str(value)


def make_paragraph(text, style):
    return Paragraph(
        escape(safe_text(text)).replace("\n", "<br/>"),
        style
    )


def prepare_image(image, max_width=76 * mm, max_height=52 * mm):

    if image is None:
        return None

    if isinstance(image, PILImage.Image):
        pil_image = image.convert("RGB")
    else:
        pil_image = PILImage.fromarray(image).convert("RGB")

    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    buffer.seek(0)

    report_image = Image(buffer)
    report_image._restrictSize(max_width, max_height)

    return report_image


def get_guidance_value(guidance, key):

    if not isinstance(guidance, dict):
        return "Not available"

    value = guidance.get(key, "Not available")

    if isinstance(value, list):
        return "\n".join("- " + str(item) for item in value)

    return safe_text(value)


# ==========================================
# PDF BACKGROUND
# ==========================================

def draw_background(canvas, document):

    canvas.saveState()

    page_width, page_height = A4

    canvas.setFillColor(BLACK)
    canvas.rect(
        0, 0,
        page_width,
        page_height,
        fill=1,
        stroke=0
    )

    canvas.setFillColor(GREEN)
    canvas.rect(
        0,
        page_height - 4,
        page_width,
        4,
        fill=1,
        stroke=0
    )

    canvas.setStrokeColor(GREEN)
    canvas.setLineWidth(0.6)

    canvas.line(
        18 * mm,
        15 * mm,
        page_width - 18 * mm,
        15 * mm
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)

    canvas.drawString(
        18 * mm,
        10 * mm,
        "LEAFCARE-AI | CSE (AIML) Mini Project"
    )

    canvas.drawRightString(
        page_width - 18 * mm,
        10 * mm,
        "Plant Health Report"
    )

    canvas.restoreState()


# ==========================================
# MAIN PDF GENERATOR
# ==========================================

def generate_pdf_report(
    leaf_image,
    filename,
    prediction,
    confidence,
    analysis_date=None,
    guidance=None,
    annotated_image=None,
    high_attention_pct=None,
    spot_count=None,
    source=None,
    severity=None,
    reliability=None,
    health_score=None,
    spread_risk=None,
    notes=""
):

    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=12 * mm,
        bottomMargin=21 * mm
    )

    styles = getSampleStyleSheet()

    # ======================================
    # TEXT STYLES
    # ======================================

    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=21,
        leading=24,
        alignment=TA_CENTER,
        textColor=GREEN,
        spaceAfter=2
    )

    subtitle_style = ParagraphStyle(
        "SubtitleStyle",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        alignment=TA_CENTER,
        textColor=LIGHT_GREEN,
        spaceAfter=5
    )

    heading_style = ParagraphStyle(
        "HeadingStyle",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=12,
        textColor=GREEN,
        spaceBefore=4,
        spaceAfter=4
    )

    body_style = ParagraphStyle(
        "BodyStyle",
        parent=styles["BodyText"],
        fontSize=7.5,
        leading=9,
        textColor=WHITE,
        alignment=TA_LEFT
    )

    label_style = ParagraphStyle(
        "LabelStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        alignment=TA_CENTER,
        textColor=LIGHT_GREEN
    )

    center_style = ParagraphStyle(
        "CenterStyle",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        alignment=TA_CENTER,
        textColor=WHITE
    )

    small_heading_style = ParagraphStyle(
        "SmallHeadingStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9,
        textColor=GREEN
    )

    # ======================================
    # DOCUMENT CONTENT
    # ======================================

    story = []

    story.append(
        Paragraph("LEAFCARE-AI", title_style)
    )

    story.append(
        Paragraph(
            "AI-POWERED PLANT HEALTH AND DISEASE DETECTION",
            subtitle_style
        )
    )

    story.append(
        HRFlowable(
            width="100%",
            thickness=1,
            color=GREEN,
            spaceAfter=5
        )
    )

    story.append(
        Paragraph(
            "PLANT HEALTH ANALYSIS REPORT",
            heading_style
        )
    )

    # ======================================
    # SIDE-BY-SIDE IMAGES
    # ======================================

    original_report_image = prepare_image(leaf_image)
    detected_report_image = prepare_image(annotated_image)

    original_content = (
        original_report_image
        if original_report_image
        else Paragraph("Image unavailable", center_style)
    )

    detected_content = (
        detected_report_image
        if detected_report_image
        else Paragraph("Image unavailable", center_style)
    )

    image_data = [
        [
            Paragraph("FOCUSED LEAF IMAGE", label_style),
            Paragraph("GRAD-CAM ATTENTION MAP", label_style)
        ],
        [
            original_content,
            detected_content
        ]
    ]

    image_table = Table(
        image_data,
        colWidths=[87 * mm, 87 * mm],
        rowHeights=[9 * mm, 57 * mm]
    )

    image_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), DARK_CARD),
            ("BOX", (0, 0), (-1, -1), 1, GREEN),
            ("INNERGRID", (0, 0), (-1, -1), 0.7, GREEN),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3)
        ])
    )

    story.append(image_table)

    if high_attention_pct is not None:
        cam_caption = (
            f"Grad-CAM high-attention region coverage: {float(high_attention_pct):.1f}% "
            "(Red/Yellow = strongest model focus)"
        )
    elif spot_count is not None:
        cam_caption = f"Grad-CAM visual attention map (coverage metric: {spot_count})"
    else:
        cam_caption = "Grad-CAM visual attention map (Red/Yellow = strongest model focus)"

    story.append(
        Paragraph(
            cam_caption,
            center_style
        )
    )

    story.append(Spacer(1, 5))

    # ======================================
    # ANALYSIS DETAILS
    # ======================================

    story.append(
        Paragraph("ANALYSIS DETAILS", heading_style)
    )

    if analysis_date is None:
        analysis_date = datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        )

    details = [
        ["File Name", safe_text(filename)],
        ["Prediction", safe_text(prediction)],
        ["Confidence", f"{float(confidence):.2f}%"],
        ["Analysis Date", safe_text(analysis_date)],
    ]

    if source:
        details.append(["Capture Source", safe_text(source)])
    if health_score is not None:
        details.append(["Leaf Health Score", f"{int(health_score)} / 100"])
    if severity:
        details.append(["Estimated Severity", safe_text(severity)])
    if spread_risk:
        details.append(["Spread Risk", safe_text(spread_risk)])
    if reliability:
        details.append(["Reliability", safe_text(reliability)])
    if notes and str(notes).strip():
        details.append(["Field Notes", make_paragraph(str(notes).strip(), body_style)])

    details_table = Table(
        details,
        colWidths=[40 * mm, 134 * mm]
    )

    details_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), DARK_CARD),
            ("TEXTCOLOR", (0, 0), (-1, -1), WHITE),
            ("TEXTCOLOR", (0, 0), (0, -1), GREEN),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.5, GREEN),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])
    )

    story.append(details_table)

    story.append(Spacer(1, 5))

    # ======================================
    # DISEASE GUIDANCE
    # ======================================

    story.append(
        Paragraph("DISEASE GUIDANCE", heading_style)
    )

    guidance_sections = [
        ("Disease Name", "name"),
        ("Symptoms", "symptoms"),
        ("Possible Causes", "causes"),
        ("Precautions", "precautions"),
        ("Prevention", "prevention"),
        ("Suggested Treatment", "treatment")
    ]

    guidance_data = []

    for section_title, key in guidance_sections:

        value = get_guidance_value(guidance, key)

        if value == "Not available":
            continue

        cell_content = [
            Paragraph(
                escape(section_title.upper()),
                small_heading_style
            ),
            Paragraph(
                escape(value).replace("\n", "<br/>"),
                body_style
            )
        ]

        guidance_data.append(cell_content)

    if guidance_data:

        guidance_table = Table(
            guidance_data,
            colWidths=[87 * mm, 87 * mm],
            hAlign="LEFT"
        )

        guidance_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), DARK_CARD),
                ("BOX", (0, 0), (-1, -1), 0.7, GREEN),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, GREEN),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4)
            ])
        )

        story.append(guidance_table)

    # ======================================
    # FORCE CONTENT TO ONE A4 PAGE
    # ======================================

    page_width, page_height = A4

    available_width = page_width - (36 * mm)

    available_height = (
        page_height - (12 * mm) - (21 * mm)
    )

    single_page_content = KeepInFrame(
        available_width,
        available_height,
        story,
        mode="shrink",
        hAlign="LEFT",
        vAlign="TOP"
    )

    document.build(
        [single_page_content],
        onFirstPage=draw_background,
        onLaterPages=draw_background
    )

    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()
