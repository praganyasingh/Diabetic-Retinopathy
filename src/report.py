"""
Generates a plain PDF report for one screening: patient info, prediction,
Grad-CAM heatmap, and clinical guidance. No email/encryption here on
purpose — that was the source of a leaked credential in an earlier version
of this idea. Add SMTP later via an environment variable if you need it.
"""

import os
import datetime
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

from src.config import REPORT_DIR


def generate_pdf_report(image_path: str, results: dict, patient: dict) -> str:
    os.makedirs(REPORT_DIR, exist_ok=True)
    filename = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(REPORT_DIR, f"report_{filename}.pdf")

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Diabetic Retinopathy AI Screening Report", styles["Title"]))
    story.append(Spacer(1, 14))

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph(f"Generated: {timestamp}", styles["Normal"]))
    story.append(Paragraph(f"Patient age: {patient.get('age')}  |  Gender: {patient.get('gender')}", styles["Normal"]))
    story.append(Spacer(1, 14))

    story.append(Paragraph(f"<b>Prediction:</b> {results['prediction']}", styles["Heading2"]))
    if results.get("confidence") is not None:
        story.append(Paragraph(f"Confidence: {results['confidence']*100:.1f}%", styles["Normal"]))
    story.append(Spacer(1, 10))

    info = results.get("clinical_info", {})
    story.append(Paragraph(info.get("summary", ""), styles["Normal"]))
    story.append(Paragraph(f"<b>Recommended action:</b> {info.get('referral_urgency','')} — {info.get('recommended_follow_up','')}", styles["Normal"]))
    story.append(Spacer(1, 14))

    if info.get("symptoms"):
        story.append(Paragraph("Symptoms", styles["Heading3"]))
        for s in info["symptoms"]:
            story.append(Paragraph(f"• {s}", styles["Normal"]))
        story.append(Spacer(1, 8))

    if info.get("treatment"):
        story.append(Paragraph("Treatment", styles["Heading3"]))
        for s in info["treatment"]:
            story.append(Paragraph(f"• {s}", styles["Normal"]))
        story.append(Spacer(1, 8))

    if info.get("complications_if_untreated"):
        story.append(Paragraph("Complications if untreated", styles["Heading3"]))
        for s in info["complications_if_untreated"]:
            story.append(Paragraph(f"• {s}", styles["Normal"]))
        story.append(Spacer(1, 14))

    if os.path.exists(image_path):
        story.append(Paragraph("Uploaded Retinal Image", styles["Heading3"]))
        story.append(RLImage(image_path, width=320, height=240))
        story.append(Spacer(1, 10))

    if results.get("heatmap_path") and os.path.exists(results["heatmap_path"]):
        story.append(Paragraph("Grad-CAM Heatmap", styles["Heading3"]))
        story.append(RLImage(results["heatmap_path"], width=320, height=240))
        story.append(Spacer(1, 10))

    story.append(Spacer(1, 16))
    story.append(Paragraph(
        "<i>This report is AI-assisted screening support, not a medical diagnosis. "
        "Please confirm findings with a qualified ophthalmologist.</i>",
        styles["Normal"],
    ))

    doc = SimpleDocTemplate(output_path, pagesize=A4)
    doc.build(story)

    return output_path
