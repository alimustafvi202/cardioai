"""Generate a PowerPoint from the completed actual-experiment outputs."""

import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs" / "metrics"
FIGURES = ROOT / "outputs" / "figures"


def title_slide(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle


def bullet_slide(prs, title, bullets):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    tf = slide.placeholders[1].text_frame
    tf.clear()
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = bullet
        p.level = 0


def image_slide(prs, title, image_path):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    slide.shapes.add_picture(str(image_path), Inches(.8), Inches(1.4), width=Inches(8.7))


def main():
    cnn = json.loads((METRICS / "cnn_metrics.json").read_text())
    lstm = json.loads((METRICS / "lstm_metrics.json").read_text())
    focal = json.loads((METRICS / "cnn_focal_metrics.json").read_text())
    ablations = json.loads((METRICS / "ablation_results.json").read_text())
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)
    title_slide(prs, "CardioExplain AI",
               "Explainable Deep Learning for Patient-Independent ECG Arrhythmia Classification")
    bullet_slide(prs, "Authors and affiliations", [
        "Muhammad Ali: Pak-Austria School of Computing Science, University of Applied Sciences and Technology (PAF-IAST), Haripur, Pakistan.",
        "Attique Ahmed and Marwa Jee: Pak-Austria Fachhochschule, School of Computing Science, Haripur, Pakistan.",
        "Contact: ali.muhammad@paf-iast.edu.pk",
    ])
    bullet_slide(prs, "Research objective", [
        "AAMI five-class heartbeat classification using MIT-BIH.",
        "Patient-independent record-level validation.",
        "1D-CNN primary model and LSTM comparator.",
        "Software-only research; no clinical deployment claim.",
    ])
    bullet_slide(prs, "Dataset and protocol", [
        "48 MIT-BIH records inventoried through WFDB.",
        "Fixed heartbeat window: 0.20 s before and 0.40 s after annotation.",
        "Records 201 and 202 kept together.",
        "No heartbeat-level crossover between partitions.",
    ])
    bullet_slide(prs, "Actual executed results", [
        f"1D-CNN: accuracy {cnn['accuracy']:.4f}; macro-F1 {cnn['macro_f1']:.4f}.",
        f"LSTM: accuracy {lstm['accuracy']:.4f}; macro-F1 {lstm['macro_f1']:.4f}.",
        f"Focal loss (50 requested epochs): accuracy {focal['accuracy']:.4f}; macro-F1 {focal['macro_f1']:.4f}.",
        f"Best 50-request ablation macro-F1: {max(a['macro_f1'] for a in ablations):.4f}.",
        "CPU-only execution; no GPU was available.",
        "Minority S/F performance remains limited.",
    ])
    image_slide(prs, "Model comparison", FIGURES / "model_comparison.png")
    image_slide(prs, "CNN confusion matrix", FIGURES / "cnn_confusion_matrix.png")
    image_slide(prs, "Explainability example", FIGURES / "explainability_example.png")
    bullet_slide(prs, "Limitations and conclusions", [
        "1D-CNN outperformed LSTM on this test split.",
        "Class-weighted training did not resolve all minority-class limitations.",
        "Grad-CAM and Integrated Gradients are interpretive, not causal.",
        "Results require external validation before any clinical interpretation.",
    ])
    bullet_slide(prs, "Data, code, ethics, and funding", [
        "Code and project artifacts: https://github.com/alimustafvi202/cardioai",
        "Dataset: MIT-BIH Arrhythmia Database via PhysioNet.",
        "No human-subject ethics approval was applicable for the de-identified/public benchmark data.",
        "No conflicts of interest; no external funding.",
    ])
    output = ROOT / "CardioExplain_AI_Final_Presentation.pptx"
    prs.save(output)
    print(output)


if __name__ == "__main__":
    main()
