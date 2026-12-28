"""Generate a 1-page CeMM / VBC Summer School Research Statement PDF."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]


def build_statement_pdf(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.48 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStmt",
        parent=styles["Title"],
        fontSize=14,
        leading=17,
        spaceAfter=3,
        textColor=colors.HexColor("#0f172a"),
    )
    sub_style = ParagraphStyle(
        "SubStmt",
        parent=styles["Normal"],
        fontSize=8.6,
        leading=11,
        alignment=1,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "H2Stmt",
        parent=styles["Heading2"],
        fontSize=10.5,
        leading=13,
        spaceBefore=7,
        spaceAfter=3,
        textColor=colors.HexColor("#1e40af"),
    )
    body_style = ParagraphStyle(
        "BodyStmt",
        parent=styles["Normal"],
        fontSize=9.0,
        leading=12.4,
        alignment=4,
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "BulletStmt",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=12.0,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=4,
    )

    story = [
        Paragraph(
            "Research Statement: Trustworthy Oracles &amp; Motif Critics for Natural-Language Regulatory DNA Design",
            title_style,
        ),
        Paragraph(
            "<i>Applicant Proposal for VBC Summer School &bull; Christoph Bock Lab (CeMM) &bull; "
            "Live Prototype: atleekumaar.github.io/ReguLens</i>",
            sub_style,
        ),
        Paragraph("1. Why Current Natural-Language-to-DNA Design Fails", h2_style),
        Paragraph(
            "Translating natural-language biological specifications (e.g., <i>\"design a hepatocyte-specific enhancer "
            "with HNF4A and ETS1 grammar, silent in erythroid cells\"</i>) into synthetic regulatory DNA is an emerging "
            "frontier for programmable gene regulation. However, closed-loop sequence design routinely fails in practice "
            "due to three oracle failure modes: <b>(i) data and chromosome leakage</b> (e.g., 300-bp vs. 400-bp length "
            "artifacts or same-chromosome overlap inflating accuracy), <b>(ii) uncalibrated single-oracle reward hacking</b> "
            "(where optimizers exploit off-target leakage or out-of-distribution k-mers without genuine transcription factor "
            "grammar), and <b>(iii) lack of mechanistic verification</b> to confirm that edits recruit biologically valid motifs.",
            body_style,
        ),
        Paragraph("2. ReguLens: Solving the Trustworthy Oracle &amp; Critic Half", h2_style),
        Paragraph(
            "Ahead of this application, I built <b>ReguLens</b>, an end-to-end open-source framework addressing these "
            "reliability bottlenecks across both genome-wide <i>GRCh38</i> elements (63,507 deduplicated 300-bp sequences) "
            "and wet-lab MPRA reporter assays (400,000 <i>malinois-mpra-regression</i> sequences across K562, HepG2, and SK-N-SH):",
            body_style,
        ),
        Paragraph(
            "&bull; <b>Leakage-Free &amp; Compute-Efficient Oracles:</b> Under strict chromosome-disjoint splits and 10-fold "
            "LOCO-CV (0.6671&plusmn;0.0088 F1), a 212K-parameter Hybrid CNN-Transformer matches a fine-tuned 53.67M-parameter "
            "NT-v2-50M foundation model (0.6685 vs. 0.6660 F1) at 252&times; fewer parameters, while temperature scaling "
            "halves calibration error (ECE 0.1013 &rarr; 0.0520).",
            bullet_style,
        ),
        Paragraph(
            "&bull; <b>Sanity-Checked Mechanistic XAI:</b> Integrated Gradients passes weight-randomization (r=0.0341) and "
            "motif-disruption (p=0.0327) checks, recovering BH-FDR-significant JASPAR 2024 motifs (Ahr::Arnt q=0.0041, "
            "SP5 q=0.0079) and TF-MoDISco-style seqlet clusters.",
            bullet_style,
        ),
        Paragraph(
            "&bull; <b>Cell-Type-Specific NL Design &amp; Generative Baselines:</b> Fine-tuning with reverse-complement "
            "augmentation on 400K MPRA sequences yields r=0.6590 (n=30,000 test) and 0.8480 AUROC on HepG2-vs-K562 "
            "differential elements (plus r=0.7195 on DeepSTARR, n=41,186). Coupled to an LLM/rule constraint schema and "
            "all-off-target hinge suppression, ReguLens-Ensemble designs HepG2-specific enhancers transferring positively to an "
            "independent <i>mpra_scgram_cnn</i> critic (+0.4067&plusmn;0.3055 &Delta;log2FC, +0.1260 specificity margin, "
            "2.68&times; IG motif enrichment), outperforming AdaLead (+0.3484 / +0.0171 margin) and PEX (+0.2078 / +0.0176).",
            bullet_style,
        ),
        Spacer(1, 4),
    ]

    tbl_data = [
        ["ReguLens Benchmark", "Key Metric", "Observed Result", "Verification"],
        ["GRCh38 Held-Out (chr20/21/X/Y)", "Test Macro-F1 (212K vs 53.7M)", "0.6685 vs 0.6660 (NT-v2)", "10-fold LOCO-CV + Temp Scaling"],
        ["Wet-Lab MPRA (400K) / DeepSTARR", "Mean Pearson r / Diff AUROC", "0.6590 (0.8480) / 0.7195", "n=30,000 MPRA / n=41,186 DeepSTARR"],
        ["HepG2 NL Design (n=20)", "Held-Out Critic & Margin", "+0.4067 / +0.1260 (2.68x IG)", "Beats AdaLead (+0.0171) & PEX (+0.0176)"],
    ]
    tbl = Table(tbl_data, colWidths=[1.95 * inch, 1.80 * inch, 1.75 * inch, 1.70 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e40af")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    story.append(tbl)

    story.append(Paragraph("3. Planned Extensions at CeMM (Christoph Bock Lab)", h2_style))
    story.append(
        Paragraph(
            "&bull; <b>Single-Cell Chromatin &amp; Multiome Conditioning:</b> Extend sequence-only MPRA oracles with "
            "cell-state-resolved scATAC-seq / multiome accessibility priors so natural-language prompts can target primary "
            "human cell types and differentiation trajectories beyond immortalized cell lines.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "&bull; <b>XAI-Regularized Generative Models:</b> Replace greedy In-Silico Mutagenesis with discrete diffusion "
            "or RL-fine-tuned DNA language models regularized directly by ReguLens's calibrated multi-critic and "
            "Integrated-Gradients motif rewards to maximize sequence diversity without sacrificing specificity.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "&bull; <b>Closing the Wet-Lab Loop:</b> Prioritize top-scoring, mechanism-verified synthetic enhancers for "
            "high-throughput MPRA or CROP-seq validation in collaboration with CeMM's experimental genomics pipeline, "
            "turning computational attribution hypotheses into iterative experimental design.",
            bullet_style,
        )
    )

    doc.build(story)
    reader = PdfReader(str(out_path))
    print(f"Generated {out_path} ({len(reader.pages)} page(s))")
    assert len(reader.pages) == 1, f"Expected 1 page, got {len(reader.pages)}"


if __name__ == "__main__":
    build_statement_pdf(ROOT / "reports" / "CeMM_VBC_Research_Statement.pdf")
