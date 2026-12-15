"""Generate a crisp 1-page academic abstract PDF for ReguLens using ReportLab."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]


def build_one_page_pdf(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.45 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontSize=14.5,
        leading=17.5,
        spaceAfter=4,
        textColor=colors.HexColor("#112233"),
    )
    sub_style = ParagraphStyle(
        "SubCustom",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        alignment=1,
        textColor=colors.HexColor("#445566"),
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontSize=10.5,
        leading=13,
        spaceBefore=6,
        spaceAfter=3,
        textColor=colors.HexColor("#1f4e79"),
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=11.8,
        alignment=4,  # justified
        spaceAfter=5,
    )
    cap_style = ParagraphStyle(
        "CapCustom",
        parent=styles["Normal"],
        fontSize=7.8,
        leading=10,
        alignment=1,
        textColor=colors.HexColor("#445566"),
        spaceAfter=4,
    )

    story = []
    story.append(
        Paragraph(
            "ReguLens: Parameter-Efficient and Explainable Regulatory DNA Classification Under Chromosome-Level Distribution Shift",
            title_style,
        )
    )
    story.append(
        Paragraph(
            "<i>Extended Abstract &bull; Computational Regulatory Genomics &bull; Built on scGRAM (GPL-3.0)</i>",
            sub_style,
        )
    )

    story.append(Paragraph("Abstract", h2_style))
    story.append(
        Paragraph(
            "<b>Motivation:</b> Deep DNA foundation models have achieved strong performance on genomic sequence benchmarks, "
            "yet their parameter counts (50M+), VRAM demands, and sensitivity to data-leakage artifacts—such as random "
            "sequence splits or class-specific length differences—limit practical deployment and mechanistic interpretation. "
            "<b>Methods:</b> Building on the scGRAM framework, we present <b>ReguLens</b>, a reproducible, sequence-only "
            "benchmarking and explainable sequence-design pipeline for classifying human (GRCh38) <b>promoter</b>, "
            "<b>enhancer</b>, and <b>background</b> elements. We curate 63,507 deduplicated, non-overlapping 300-bp "
            "sequences (removing the 300-bp vs. 400-bp length artifact) under strict chromosome-disjoint splits "
            "(Train: chr1–17; Val: chr18–19; Test: chr20, chr21, chrX, chrY) and 10-fold leave-one-chromosome-group-out "
            "cross-validation (LOCO-CV). <b>Results:</b> On held-out chromosomes (n=7,737), a compact 212K-parameter "
            "hybrid CNN-Transformer (Macro-F1=0.6685; 3-seed 0.6892&plusmn;0.0120) matches or exceeds both frozen "
            "(0.6624) and last-two-block fine-tuned (0.6660) 53.67M-parameter Nucleotide Transformer v2-50M using "
            "<b>252&times; fewer parameters</b> and <b>3.5&times; less peak VRAM</b>. A 51K-parameter depthwise-separable "
            "CNN generalizes across all 10 LOCO-CV folds (Macro-F1=0.6671&plusmn;0.0088) and transfers zero-shot to "
            "external benchmarks (GenomicBenchmarks non-TATA promoters AUROC=0.8407; wet-lab malinois-mpra reporter "
            "activity Spearman r=0.2262, p=4.11e-36). Integrated Gradients passes weight-randomization (r=0.0341) and "
            "motif-disruption (p=0.0327) sanity checks, recovers FDR-significant JASPAR 2024 promoter motifs (Ahr::Arnt "
            "q=0.0041, SP5 q=0.0079), and drives a calibrated ensemble sequence-design loop achieving 5.17&times; motif "
            "attribution enrichment.",
            body_style,
        )
    )

    story.append(Paragraph("Held-Out Chromosome Comparison (GRCh38, chr20/21/X/Y, n=7,737)", h2_style))
    table_data = [
        ["Model", "Params", "Peak VRAM", "Test Acc", "Macro-F1", "AUROC", "AUPRC"],
        ["scgram_cnn (seq-only)", "897,859", "135.1 MB", "0.6827", "0.6569", "0.8416", "0.7201"],
        ["lightweight_cnn", "51,203", "97.9 MB", "0.6802", "0.6507", "0.8345", "0.7014"],
        ["hybrid_transformer", "212,579", "156.2 MB", "0.6850", "0.6685", "0.8367", "0.7080"],
        ["NT-v2-50M (frozen + MLP)", "53.67M", "466.5 MB", "0.6682", "0.6624", "0.8452", "0.7157"],
        ["NT-v2-50M (fine-tuned last 2)", "53.67M (8.53M)", "551.8 MB", "0.6832", "0.6660", "0.8493", "0.7217"],
    ]
    tbl = Table(table_data, colWidths=[1.85 * inch, 0.95 * inch, 0.85 * inch, 0.72 * inch, 0.75 * inch, 0.72 * inch, 0.72 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f7fa")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 6))

    fig_path = ROOT / "results" / "figures" / "01_model_efficiency_pareto.png"
    if fig_path.exists():
        img = Image(str(fig_path), width=6.6 * inch, height=2.55 * inch)
        story.append(img)
        story.append(
            Paragraph(
                "<b>Figure 1:</b> Held-out chromosome performance vs. parameter count and peak VRAM (Kaggle GPU). "
                "Compact task-specific models rival 53.67M-parameter NT-v2-50M at a fraction of the compute cost.",
                cap_style,
            )
        )

    story.append(
        Paragraph(
            "<b>Keywords:</b> Regulatory Genomics &bull; Explainable AI &bull; Integrated Gradients &bull; "
            "Chromosome Generalization &bull; JASPAR &bull; Sequence Design &bull; "
            "<b>Upstream Foundation:</b> GudaLab/scGRAM (GPL-3.0).",
            cap_style,
        )
    )

    doc.build(story)
    reader = PdfReader(str(out_path))
    print(f"Generated {out_path} ({len(reader.pages)} page(s))")
    assert len(reader.pages) == 1, f"Expected 1 page, got {len(reader.pages)}"


if __name__ == "__main__":
    build_one_page_pdf(ROOT / "reports" / "ReguLens_1Page_Abstract.pdf")
