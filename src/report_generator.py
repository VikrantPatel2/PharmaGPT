
from io import BytesIO
from html import escape
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable,
    KeepTogether
)


def clean_text(text):
    """
    Make text compatible with ReportLab's built-in fonts.
    """

    text = str(text)

    return text.encode(
        "latin-1",
        errors="replace"
    ).decode("latin-1")


def generate_chat_pdf(messages):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=22,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#176B87"),
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        alignment=TA_CENTER,
        textColor=colors.grey,
        spaceAfter=20
    )

    question_style = ParagraphStyle(
        "Question",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#176B87"),
        spaceBefore=12,
        spaceAfter=6
    )

    answer_style = ParagraphStyle(
        "Answer",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        spaceAfter=8
    )

    source_style = ParagraphStyle(
        "Sources",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#555555"),
        leftIndent=10,
        spaceAfter=3
    )

    story = []

    # Report title

    story.append(
        Paragraph(
            "PharmaGPT",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Pharmaceutical Knowledge Assistant - Chat Report",
            subtitle_style
        )
    )

    # Report details

    generated_time = datetime.now().strftime(
        "%d %B %Y, %I:%M %p"
    )

    story.append(
        Paragraph(
            f"<b>Generated:</b> {generated_time}",
            answer_style
        )
    )

    story.append(
        HRFlowable(
            width="100%",
            thickness=1,
            color=colors.HexColor("#176B87")
        )
    )

    story.append(Spacer(1, 12))

    # Conversation content

    question_number = 0

    for index, message in enumerate(messages):

        role = message.get("role")
        content = clean_text(message.get("content", ""))

        safe_content = escape(content).replace(
            "\n", "<br/>"
        )

        if role == "user":

            question_number += 1

            story.append(
                Paragraph(
                    f"Question {question_number}",
                    question_style
                )
            )

            story.append(
                Paragraph(
                    safe_content,
                    answer_style
                )
            )

        elif role == "assistant":

            section = []

            section.append(
                Paragraph(
                    "<b>PharmaGPT Answer</b>",
                    answer_style
                )
            )

            section.append(
                Paragraph(
                    safe_content,
                    answer_style
                )
            )

            sources = message.get("sources", [])

            if sources:

                section.append(
                    Paragraph(
                        "<b>Source References:</b>",
                        answer_style
                    )
                )

                for source in sources:

                    source_name = escape(
                        clean_text(source.get("source", "Unknown"))
                    )

                    page = escape(
                        clean_text(source.get("page", "Unknown"))
                    )

                    section.append(
                        Paragraph(
                            f"- {source_name} | Page {page}",
                            source_style
                        )
                    )

            section.append(Spacer(1, 8))

            story.append(KeepTogether(section))

            story.append(
                HRFlowable(
                    width="100%",
                    thickness=0.5,
                    color=colors.lightgrey
                )
            )

    if question_number == 0:

        story.append(
            Paragraph(
                "No conversation is available to export.",
                answer_style
            )
        )

    # Disclaimer

    story.append(Spacer(1, 18))

    story.append(
        Paragraph(
            "<b>Disclaimer:</b> This report is generated "
            "from an AI-powered educational document assistant. "
            "It is not a substitute for approved pharmaceutical "
            "procedures, regulatory guidance, or qualified "
            "professional judgment.",
            source_style
        )
    )

    # Page numbering

    def add_page_number(canvas, doc):

        canvas.saveState()

        canvas.setFont("Helvetica", 8)

        canvas.setFillColor(colors.grey)

        canvas.drawString(
            20 * mm,
            12 * mm,
            "PharmaGPT - Chat Report"
        )

        canvas.drawRightString(
            A4[0] - 20 * mm,
            12 * mm,
            f"Page {doc.page}"
        )

        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number
    )

    pdf_bytes = buffer.getvalue()

    buffer.close()

    return pdf_bytes
