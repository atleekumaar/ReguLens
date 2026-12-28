"""Generate a self-contained interactive HTML research dashboard (docs/index.html) for GitHub Pages."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    res_dir = ROOT / "results" / "metrics"
    if not (res_dir / "phase4_model_comparison.json").exists():
        res_dir = ROOT / "results" / "kaggle_run" / "ReguLens" / "results"

    payload = {
        "phase4": _read_json(res_dir / "phase4_model_comparison.json"),
        "phase6": _read_json(res_dir / "phase6_generalization.json"),
        "loco": _read_json(res_dir / "loco_ablation_summary.json"),
        "xai": _read_json(res_dir / "cross_model_xai.json"),
        "design": _read_json(ROOT / "results" / "metrics" / "nl_design_example.json"),
        "mpra": _read_json(ROOT / "results" / "metrics" / "real_mpra_eval.json"),
        "mpra_finetune": _read_json(ROOT / "results" / "metrics" / "mpra_finetune_eval.json"),
        "deepstarr": _read_json(ROOT / "results" / "metrics" / "deepstarr_eval.json"),
        "celltype_design": _read_json(ROOT / "results" / "metrics" / "celltype_nl_design_example.json"),
        "celltype_batch": _read_json(ROOT / "results" / "metrics" / "celltype_batch_design_eval.json"),
        "gen_baselines": _read_json(ROOT / "results" / "metrics" / "generative_baselines_eval.json"),
        "batch_design": _read_json(ROOT / "results" / "metrics" / "batch_design_eval.json"),
        "jaspar": _read_json(res_dir / "jaspar_fdr_enrichment.json"),
        "nt_v2_50m": {
            "frozen": {"params": 53670000, "vram_mb": 466.46, "macro_f1": 0.6624, "auroc": 0.8452},
            "finetuned": {"params": 53670000, "vram_mb": 551.84, "macro_f1": 0.6660, "auroc": 0.8493},
        },
    }

    mpra_ft = payload["mpra_finetune"]["test_metrics"]
    mpra_r = mpra_ft["mean_pearson_r"]
    mpra_auroc = mpra_ft["hepg2_vs_k562_specificity"]["differential_auroc"]
    mpra_diff_n = mpra_ft["hepg2_vs_k562_specificity"]["differential_n"]
    cd_margin = payload["celltype_design"]["specificity_margin"]
    cd_gc = round(payload["celltype_design"]["final_gc"] * 100, 1)
    cb_critic = payload["celltype_batch"]["heldout_critic_mean_delta_hepg2"]
    ds_r = payload["deepstarr"]["test_metrics"]["mean_pearson_r"]
    ds_dev = payload["deepstarr"]["test_metrics"]["per_task"]["Dev"]["pearson_r"]
    ds_hk = payload["deepstarr"]["test_metrics"]["per_task"]["Hk"]["pearson_r"]

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ReguLens — Interactive Research Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #f4f7fb;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --text: #0f172a;
      --muted: #64748b;
      --border: #e2e8f0;
      --accent: #2563eb;
      --accent-soft: #eff6ff;
      --success: #16a34a;
      --mut-bg: #bbf7d0;
      --mut-text: #14532d;
      --code-bg: #0f172a;
      --code-text: #e2e8f0;
      --shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
    }}
    [data-theme="dark"] {{
      --bg: #0b1120;
      --surface: #111827;
      --surface-alt: #1e293b;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --border: #1f2937;
      --accent: #60a5fa;
      --accent-soft: rgba(59, 130, 246, 0.14);
      --success: #4ade80;
      --mut-bg: #166534;
      --mut-text: #dcfce7;
      --code-bg: #020617;
      --code-text: #e2e8f0;
      --shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      margin: 0;
      background: var(--bg);
      color: var(--text);
      transition: background 0.2s ease, color 0.2s ease;
    }}
    header {{
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
      color: #f8fafc;
      padding: 22px 32px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }}
    .header-inner {{
      max-width: 1240px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
    }}
    header h1 {{ margin: 0 0 6px 0; font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }}
    header p {{ margin: 0; color: #cbd5e1; font-size: 13.5px; }}
    .header-actions {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .pill {{
      display: inline-block;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 12.5px;
      font-weight: 600;
      text-decoration: none;
      color: #e2e8f0;
      background: rgba(255, 255, 255, 0.1);
      border: 1px solid rgba(255, 255, 255, 0.16);
      transition: background 0.15s ease;
    }}
    .pill:hover {{ background: rgba(255, 255, 255, 0.2); }}
    .theme-btn {{
      padding: 7px 14px;
      border-radius: 999px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      border: 1px solid rgba(255, 255, 255, 0.22);
      background: rgba(255, 255, 255, 0.12);
      color: #f8fafc;
    }}
    .theme-btn:hover {{ background: rgba(255, 255, 255, 0.22); }}
    .container {{ max-width: 1240px; margin: 24px auto; padding: 0 20px 36px; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: var(--shadow);
      transition: transform 0.15s ease;
    }}
    .card:hover {{ transform: translateY(-2px); }}
    .card .label {{ font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }}
    .card .val {{ font-size: 24px; font-weight: 700; margin-top: 6px; color: var(--text); }}
    .card .sub {{ font-size: 12px; color: var(--success); margin-top: 4px; line-height: 1.4; }}
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 22px;
      box-shadow: var(--shadow);
    }}
    .panel h2 {{
      margin: 0 0 14px 0;
      font-size: 17px;
      font-weight: 650;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
      color: var(--text);
    }}
    .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; }}
    @media (max-width: 560px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
    .seq-box {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.5px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      word-break: break-all;
      line-height: 1.75;
    }}
    .mut {{ background: var(--mut-bg); color: var(--mut-text); font-weight: 700; padding: 1px 3px; border-radius: 3px; }}
    .note {{
      background: var(--accent-soft);
      border-left: 4px solid var(--accent);
      padding: 10px 14px;
      font-size: 13px;
      border-radius: 6px;
      margin-top: 10px;
      line-height: 1.5;
    }}
    .input-field {{
      padding: 10px 12px;
      font-size: 13.5px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface-alt);
      color: var(--text);
    }}
    .btn-primary {{
      padding: 10px 16px;
      font-size: 13px;
      font-weight: 600;
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 8px;
      cursor: pointer;
    }}
    .btn-primary:disabled {{ opacity: 0.6; cursor: wait; }}
    pre.schema {{
      background: var(--code-bg);
      color: var(--code-text);
      padding: 14px;
      border-radius: 8px;
      font-size: 12.5px;
      overflow-x: auto;
      border: 1px solid var(--border);
    }}
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div>
        <h1>ReguLens — Interactive Regulatory DNA Research Dashboard</h1>
        <p>Human GRCh38 (300 bp) &bull; Wet-Lab MPRA (K562 / HepG2 / SK-N-SH) &bull; Sanity-Checked XAI &amp; NL-Guided Design</p>
      </div>
      <div class="header-actions">
        <a class="pill" href="https://github.com/atleekumaar/ReguLens" target="_blank">GitHub Repo</a>
        <a class="pill" href="https://github.com/atleekumaar/ReguLens/blob/main/reports/ReguLens_1Page_Abstract.pdf" target="_blank">1-Page Abstract</a>
        <a class="pill" href="https://github.com/atleekumaar/ReguLens/blob/main/reports/CeMM_VBC_Research_Statement.pdf" target="_blank">CeMM Statement</a>
        <button id="themeToggle" class="theme-btn" type="button">Dark Mode</button>
      </div>
    </div>
  </header>

  <div class="container">
    <div class="cards">
      <div class="card"><div class="label">GRCh38 Dataset Scale</div><div class="val">63,507</div><div class="sub">Non-overlapping 300-bp seqs</div></div>
      <div class="card"><div class="label">Best Test Macro-F1</div><div class="val">0.6685</div><div class="sub">hybrid_transformer (0.6892&plusmn;0.0120 3-seed)</div></div>
      <div class="card"><div class="label">vs. NT-v2-50M (53.67M)</div><div class="val">252&times; smaller</div><div class="sub">Matches fine-tuned NT (0.6660 F1)</div></div>
      <div class="card"><div class="label">10-Fold LOCO-CV</div><div class="val">0.6671 &plusmn; 0.0088</div><div class="sub">AUROC 0.8360 &plusmn; 0.0069 (chr1–22+X)</div></div>
      <div class="card"><div class="label">MPRA Fine-Tuned (400K)</div><div class="val">r = {mpra_r:.4f}</div><div class="sub">n=30,000 test (up from 0.1747)</div></div>
      <div class="card"><div class="label">HepG2 vs K562 AUROC</div><div class="val">{mpra_auroc:.4f}</div><div class="sub">Differential elements (n={mpra_diff_n:,})</div></div>
      <div class="card"><div class="label">DeepSTARR (402K)</div><div class="val">r = {ds_r:.4f}</div><div class="sub">Dev {ds_dev:.3f} / Hk {ds_hk:.3f} (n=41,186)</div></div>
      <div class="card"><div class="label">Cell-Type NL Design</div><div class="val">+{cd_margin:.2f} margin</div><div class="sub">HepG2-specific, {cd_gc}% GC (+{cb_critic:.2f} critic)</div></div>
      <div class="card"><div class="label">Ensemble NL Design</div><div class="val">5.17&times; IG</div><div class="sub">Dinucleotide JSD 0.00288 (n=20)</div></div>
    </div>

    <div class="grid2">
      <div class="panel"><h2>1. Model Efficiency Pareto (Params vs. Macro-F1)</h2><div id="paretoChart" style="height:350px;"></div></div>
      <div class="panel"><h2>2. Per-Class Test F1 Breakdown</h2><div id="perClassChart" style="height:350px;"></div></div>
    </div>

    <div class="grid2">
      <div class="panel"><h2>3. Unseen Chromosome Generalization</h2><div id="chromChart" style="height:350px;"></div></div>
      <div class="panel"><h2>4. Calibration ECE (Before vs. After Temp Scaling)</h2><div id="eceChart" style="height:350px;"></div></div>
    </div>

    <div class="panel">
      <h2>5. Cross-Model JASPAR Motif Hypotheses (Top-2 IG Windows, n=60)</h2>
      <div id="motifChart" style="height:360px;"></div>
      <div style="margin-top:12px; display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
        <input id="jasparSearchInput" class="input-field" type="text" placeholder="Filter TF motif (e.g., SP1, ETS1, NRF1, AP-1)..." style="flex:1; min-width:200px;" />
        <select id="jasparClassSelect" class="input-field" style="min-width:190px;">
          <option value="promoter_vs_background_top15">Promoter vs. Background</option>
          <option value="enhancer_vs_background_top15">Enhancer vs. Background</option>
        </select>
        <select id="jasparSortSelect" class="input-field" style="min-width:160px;">
          <option value="odds_ratio">Sort: Odds Ratio</option>
          <option value="p_value">Sort: p-value</option>
          <option value="fdr_q">Sort: FDR q-value</option>
        </select>
      </div>
      <div id="jasparTableWrap" style="margin-top:10px; overflow-x:auto;"></div>
      <div class="note"><strong>Scientific Caveat:</strong> High nucleotide attribution and JASPAR motif similarity represent model-generated hypotheses, not experimentally validated <em>in-vivo</em> transcription factor binding.</div>
    </div>

    <div class="panel">
      <h2>6. Natural-Language-Guided DNA Design Trajectory (GRCh38 3-Class)</h2>
      <div id="designChart" style="height:320px;"></div>
      <p><strong>Prompt:</strong> <code id="nlPrompt"></code></p>
      <p><strong>Designed Sequence (300 bp, mutated bases highlighted in green):</strong></p>
      <div id="seqDiff" class="seq-box"></div>
    </div>

    <div class="grid2">
      <div class="panel">
        <h2>7. Multi-Domain Activity: MPRA &amp; DeepSTARR</h2>
        <div id="mpraChart" style="height:340px;"></div>
        <div class="note"><strong>Cross-Assay Generalization:</strong> <code>hybrid_transformer</code> achieves <strong>r={mpra_r:.4f}</strong> on human MPRA (n=30,000; HepG2-vs-K562 AUROC={mpra_auroc:.4f}) and <strong>r={ds_r:.4f}</strong> on DeepSTARR enhancers (Dev r={ds_dev:.4f}, Hk r={ds_hk:.4f}; n=41,186 test).</div>
      </div>
      <div class="panel">
        <h2>8. Cell-Type NL Design: HepG2-Specific Enhancer</h2>
        <div id="cellDesignChart" style="height:340px;"></div>
        <div class="note"><strong>Held-Out Critic Transfer (n=20):</strong> Off-target <code>K562</code> &amp; <code>SKNSH</code> stay suppressed (&le;0.30 log2FC) while <code>HepG2</code> reaches +1.53 log2FC (margin +{cd_margin:.4f}, GC 47.0%), transferring positively to an independent <code>scgram_cnn</code> MPRA critic (<strong>+{cb_critic:.4f} &Delta;log2FC</strong>).</div>
      </div>
    </div>

    <div class="panel">
      <h2>9. Live Natural-Language Constraint Parser (Groq LLM + Browser Fallback) &amp; Sequence Diff</h2>
      <p>Enter any biological prompt below. Optionally paste a <strong>Groq API Key</strong> (stored only in your browser's <code>localStorage</code>, never sent to our repo) to parse complex biological synonyms with <code>openai/gpt-oss-20b</code>, or use the built-in browser parser:</p>
      <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
        <input id="groqKeyInput" class="input-field" type="password" placeholder="Optional: Groq API Key (gsk_...) for live LLM parsing" style="flex:1; min-width:240px;" />
        <button id="llmParseBtn" class="btn-primary" type="button">Parse with Groq LLM</button>
      </div>
      <input id="livePromptInput" class="input-field" type="text" style="width:100%; margin-bottom:12px;" />
      <pre id="liveSchemaOut" class="schema"></pre>
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-top:8px;">
        <p style="margin:0;"><strong>Designed Cell-Type Sequence (200 bp, hover any base/motif for edit &amp; IG lens):</strong></p>
        <button id="downloadFastaBtn" class="btn-primary" type="button" style="padding:5px 12px; font-size:0.82rem;">Download Annotated FASTA</button>
      </div>
      <div id="cellSeqDiff" class="seq-box" style="margin-top:8px;"></div>
      <div id="cellSeqLens" class="note" style="margin-top:8px; font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:0.82rem;">Hover over any highlighted green base or motif in the 200-bp sequence above to inspect position, edit type, motif identity, and predicted Δlog2FC.</div>
    </div>

    <div class="panel">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <h2 style="margin:0;">10. Generative Design Baselines vs. ReguLens-Ensemble (Held-Out scgram_cnn Critic, n=20)</h2>
        <div style="display:flex; gap:6px; flex-wrap:wrap;">
          <button class="btn-primary gb-metric-btn" data-metric="activity" type="button" style="padding:4px 10px; font-size:0.8rem;">Activity &amp; Margin</button>
          <button class="btn-primary gb-metric-btn" data-metric="realism" type="button" style="padding:4px 10px; font-size:0.8rem; opacity:0.65;">Realism &amp; Diversity</button>
          <button class="btn-primary gb-metric-btn" data-metric="gc" type="button" style="padding:4px 10px; font-size:0.8rem; opacity:0.65;">GC Convergence</button>
        </div>
      </div>
      <div id="genBaselinesChart" style="height:340px; margin-top:8px;"></div>
      <div class="note"><strong>Standard SOTA Baselines:</strong> Under identical evaluation budgets on 20 held-out MPRA test sequences, <code>ReguLens-Ensemble</code> outperforms <code>Random-Mut</code>, <code>PEX</code>, and <code>AdaLead</code> on both independent held-out <code>scgram_cnn</code> <strong>&Delta;HepG2 (+0.4067)</strong> and <strong>specificity margin (+0.1260 vs. +0.0171)</strong> while converging closest to the 50% GC target (47.34%).</div>
    </div>
  </div>

  <script>
    const DATA = {json.dumps(payload)};
    const models = ["scgram_cnn", "lightweight_cnn", "hybrid_transformer"];
    const colors = ["#3b82f6", "#22c55e", "#f97316"];
    const classes = ["background", "promoter", "enhancer"];
    const mpraCells = ["K562", "HepG2", "SKNSH"];

    function getChartTheme() {{
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      return {{
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: {{ color: isDark ? "#e2e8f0" : "#1e293b" }},
        gridcolor: isDark ? "#1f2937" : "#e2e8f0"
      }};
    }}

    function renderAllCharts() {{
      const t = getChartTheme();
      const baseAxis = {{ gridcolor: t.gridcolor, zerolinecolor: t.gridcolor }};

      // 1. Pareto (clean non-overlapping labels + rich hover)
      const paretoNames = ["scgram_cnn", "lightweight_cnn", "hybrid_transformer", "NT-v2-50M (frozen)", "NT-v2-50M (fine-tuned)"];
      const paretoX = [...models.map(m => DATA.phase4.models[m].n_params), DATA.nt_v2_50m.frozen.params, DATA.nt_v2_50m.finetuned.params];
      const paretoY = [...models.map(m => DATA.phase4.models[m].test.macro_f1), DATA.nt_v2_50m.frozen.macro_f1, DATA.nt_v2_50m.finetuned.macro_f1];
      const paretoVram = [...models.map(m => DATA.phase4.models[m].peak_memory_mb), DATA.nt_v2_50m.frozen.vram_mb, DATA.nt_v2_50m.finetuned.vram_mb];
      const paretoColors = [...colors, "#a855f7", "#ec4899"];
      const textPos = ["top center", "bottom center", "top center", "bottom left", "top left"];

      Plotly.newPlot("paretoChart", [{{
        x: paretoX,
        y: paretoY,
        text: paretoNames,
        hovertext: paretoNames.map((m, i) => `<b>${{m}}</b><br>Params: ${{paretoX[i].toLocaleString()}}<br>VRAM: ${{paretoVram[i]}} MB<br>Macro-F1: ${{paretoY[i].toFixed(4)}}`),
        mode: "markers+text",
        textposition: textPos,
        textfont: {{ size: 11, color: t.font.color }},
        hoverinfo: "text",
        marker: {{ size: paretoVram.map(v => Math.max(13, Math.min(34, v * 0.065))), color: paretoColors, line: {{ width: 1.5, color: "#ffffff" }} }}
      }}], {{
        paper_bgcolor: t.paper_bgcolor,
        plot_bgcolor: t.plot_bgcolor,
        font: t.font,
        xaxis: {{ ...baseAxis, type: "log", title: "Parameters (log scale)", range: [4.3, 8.2] }},
        yaxis: {{ ...baseAxis, title: "Held-Out Test Macro-F1", range: [0.642, 0.678] }},
        margin: {{ t: 20, r: 24, b: 50, l: 58 }}
      }}, {{ responsive: true }});

      // 2. Per-class F1
      Plotly.newPlot("perClassChart", models.map((m, i) => ({{
        x: classes,
        y: classes.map(c => DATA.phase4.models[m].test.per_class[c]["f1-score"]),
        name: m,
        type: "bar",
        marker: {{ color: colors[i] }}
      }})), {{
        paper_bgcolor: t.paper_bgcolor,
        plot_bgcolor: t.plot_bgcolor,
        font: t.font,
        barmode: "group",
        xaxis: baseAxis,
        yaxis: {{ ...baseAxis, title: "Test F1-Score", range: [0, 0.88] }},
        margin: {{ t: 20, r: 20, b: 40, l: 55 }}
      }}, {{ responsive: true }});

      // 3. Per-chromosome
      const chroms = ["chr20", "chr21", "chrX", "chrY"];
      Plotly.newPlot("chromChart", models.map((m, i) => ({{
        x: chroms,
        y: chroms.map(c => DATA.phase6.models[m].per_chromosome[c].macro_f1),
        name: m,
        type: "bar",
        marker: {{ color: colors[i] }}
      }})), {{
        paper_bgcolor: t.paper_bgcolor,
        plot_bgcolor: t.plot_bgcolor,
        font: t.font,
        barmode: "group",
        xaxis: baseAxis,
        yaxis: {{ ...baseAxis, title: "Macro-F1", range: [0, 0.8] }},
        margin: {{ t: 20, r: 20, b: 40, l: 55 }}
      }}, {{ responsive: true }});

      // 4. ECE
      Plotly.newPlot("eceChart", [
        {{ x: models, y: models.map(m => DATA.phase6.models[m].test_ece_before), name: "Before Temp Scaling", type: "bar", marker: {{ color: "#ef4444" }} }},
        {{ x: models, y: models.map(m => DATA.phase6.models[m].test_ece_after), name: "After Temp Scaling", type: "bar", marker: {{ color: "#3b82f6" }} }}
      ], {{
        paper_bgcolor: t.paper_bgcolor,
        plot_bgcolor: t.plot_bgcolor,
        font: t.font,
        barmode: "group",
        xaxis: baseAxis,
        yaxis: {{ ...baseAxis, title: "Expected Calibration Error" }},
        margin: {{ t: 20, r: 20, b: 40, l: 55 }}
      }}, {{ responsive: true }});

      // 5. Motif enrichment heatmap
      const motifNames = ["SP1 (GC-box)", "ETS1", "AP-1 (FOS::JUN)", "YY1", "TBP (TATA-box)", "NRF1"];
      Plotly.newPlot("motifChart", [{{
        z: classes.map(c => motifNames.map(mt => DATA.xai.class_motif_counts.hybrid_transformer[c][mt] || 0)),
        x: motifNames,
        y: classes,
        type: "heatmap",
        colorscale: "YlGnBu"
      }}], {{
        paper_bgcolor: t.paper_bgcolor,
        plot_bgcolor: t.plot_bgcolor,
        font: t.font,
        margin: {{ t: 20, r: 20, b: 70, l: 90 }}
      }}, {{ responsive: true }});

      // 6. NL Design trajectory
      const trajX = ["Seed", ...DATA.design.edits.map(e => e.type === "motif_insertion" ? e.tf_name.split(" ")[0] : `ISM ${{e.step}}`)];
      const trajY = [DATA.design.initial_probs.enhancer, ...DATA.design.edits.map(e => e.target_prob)];
      Plotly.newPlot("designChart", [{{
        x: trajX, y: trajY, mode: "lines+markers", line: {{ width: 3, color: "#3b82f6" }}, marker: {{ size: 8 }}
      }}], {{
        paper_bgcolor: t.paper_bgcolor,
        plot_bgcolor: t.plot_bgcolor,
        font: t.font,
        xaxis: baseAxis,
        yaxis: {{ ...baseAxis, title: "P(enhancer)", range: [0.45, 0.9] }},
        margin: {{ t: 20, r: 20, b: 60, l: 55 }}
      }}, {{ responsive: true }});

      // 7. MPRA + DeepSTARR Multi-Domain Performance
      const domainTasks = ["K562", "HepG2", "SKNSH", "DeepSTARR Dev", "DeepSTARR Hk"];
      const domainPearson = [
        ...mpraCells.map(c => DATA.mpra_finetune.test_metrics.per_cell[c].pearson_r),
        DATA.deepstarr.test_metrics.per_task.Dev.pearson_r,
        DATA.deepstarr.test_metrics.per_task.Hk.pearson_r
      ];
      const domainSpearman = [
        ...mpraCells.map(c => DATA.mpra_finetune.test_metrics.per_cell[c].spearman_r),
        DATA.deepstarr.test_metrics.per_task.Dev.spearman_r,
        DATA.deepstarr.test_metrics.per_task.Hk.spearman_r
      ];
      Plotly.newPlot("mpraChart", [
        {{ x: domainTasks, y: domainPearson, name: "Test Pearson r", type: "bar", marker: {{ color: "#3b82f6" }} }},
        {{ x: domainTasks, y: domainSpearman, name: "Test Spearman rho", type: "bar", marker: {{ color: "#22c55e" }} }}
      ], {{
        paper_bgcolor: t.paper_bgcolor,
        plot_bgcolor: t.plot_bgcolor,
        font: t.font,
        barmode: "group",
        xaxis: baseAxis,
        yaxis: {{ ...baseAxis, title: "Held-Out Test Correlation", range: [0, 0.85] }},
        margin: {{ t: 20, r: 20, b: 45, l: 55 }}
      }}, {{ responsive: true }});

      // 8. Cell-Type NL Design Before vs After
      const cd = DATA.celltype_design;
      Plotly.newPlot("cellDesignChart", [
        {{ x: mpraCells, y: mpraCells.map(c => cd.initial_log2fc[c]), name: "Initial Seed", type: "bar", marker: {{ color: "#94a3b8" }} }},
        {{ x: mpraCells, y: mpraCells.map(c => cd.final_log2fc[c]), name: "Designed (HepG2-specific)", type: "bar", marker: {{ color: "#3b82f6" }} }}
      ], {{
        paper_bgcolor: t.paper_bgcolor,
        plot_bgcolor: t.plot_bgcolor,
        font: t.font,
        barmode: "group",
        xaxis: baseAxis,
        yaxis: {{ ...baseAxis, title: "Predicted MPRA log2FC" }},
        margin: {{ t: 20, r: 20, b: 40, l: 55 }}
      }}, {{ responsive: true }});

      // 10. Generative Baselines Comparison (Interactive Metric Switcher)
      window.renderGenBaselines = function(metricMode) {{
        const t2 = getChartTheme();
        const ax2 = {{ gridcolor: t2.gridcolor, zerolinecolor: t2.gridcolor }};
        const gbMethods = ["Random-Mut", "PEX", "AdaLead", "ReguLens-Ensemble"];
        let traces = [];
        let yTitle = "Held-Out scgram_cnn log2FC (n=20)";
        if (metricMode === "realism") {{
          traces = [
            {{ x: gbMethods, y: gbMethods.map(m => DATA.gen_baselines.methods[m].mean_dinucleotide_jsd), name: "Dinucleotide JSD (lower=natural)", type: "bar", marker: {{ color: "#f97316" }} }},
            {{ x: gbMethods, y: gbMethods.map(m => DATA.gen_baselines.methods[m].mean_top5_diversity), name: "Top-5 Edit Diversity", type: "bar", marker: {{ color: "#a855f7" }} }}
          ];
          yTitle = "Divergence / Diversity";
        }} else if (metricMode === "gc") {{
          traces = [
            {{ x: gbMethods, y: gbMethods.map(m => DATA.gen_baselines.methods[m].mean_final_gc * 100), name: "Final GC% (Target: 50%)", type: "bar", marker: {{ color: "#14b8a6" }} }}
          ];
          yTitle = "GC Content (%)";
        }} else {{
          traces = [
            {{ x: gbMethods, y: gbMethods.map(m => DATA.gen_baselines.methods[m].heldout_critic_delta_hepg2), name: "Held-Out Critic ΔHepG2", type: "bar", marker: {{ color: "#3b82f6" }} }},
            {{ x: gbMethods, y: gbMethods.map(m => DATA.gen_baselines.methods[m].heldout_critic_specificity_margin), name: "Held-Out Specificity Margin", type: "bar", marker: {{ color: "#22c55e" }} }}
          ];
        }}
        Plotly.newPlot("genBaselinesChart", traces, {{
          paper_bgcolor: t2.paper_bgcolor,
          plot_bgcolor: t2.plot_bgcolor,
          font: t2.font,
          barmode: "group",
          xaxis: ax2,
          yaxis: {{ ...ax2, title: yTitle }},
          margin: {{ t: 20, r: 20, b: 45, l: 55 }}
        }}, {{ responsive: true }});
      }};
      window.renderGenBaselines(window.__gbMetricMode || "activity");
    }}

    // Theme initialization & toggle
    const themeBtn = document.getElementById("themeToggle");
    function setTheme(theme) {{
      document.documentElement.setAttribute("data-theme", theme);
      themeBtn.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
      try {{ localStorage.setItem("regulens_theme", theme); }} catch (e) {{}}
      renderAllCharts();
    }}
    let initTheme = "light";
    try {{
      const saved = localStorage.getItem("regulens_theme");
      if (saved === "dark" || saved === "light") initTheme = saved;
      else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) initTheme = "dark";
    }} catch (e) {{}}
    setTheme(initTheme);
    themeBtn.addEventListener("click", () => {{
      const curr = document.documentElement.getAttribute("data-theme");
      setTheme(curr === "dark" ? "light" : "dark");
    }});

    // Sequence highlights
    document.getElementById("nlPrompt").textContent = DATA.design.design_spec.prompt;
    const seq = DATA.design.designed_sequence;
    const mutPos = new Set();
    DATA.design.edits.forEach(e => {{
      if (e.type === "motif_insertion") {{
        for (let k = e.pos; k < e.pos + e.inserted.length; k++) mutPos.add(k);
      }} else {{
        mutPos.add(e.pos);
      }}
    }});
    document.getElementById("seqDiff").innerHTML = seq.split("").map((ch, idx) => mutPos.has(idx) ? `<span class="mut">${{ch}}</span>` : ch).join("");

    // 9. Live Client-Side NL Constraint Parser + Optional Browser Groq LLM
    const motifMap = {{
      hnf4a: "MA0114.4_HNF4A", foxa1: "MA0148.4_FOXA1", gata1: "MA0035.4_GATA1",
      rest: "MA0138.2_REST", "ap-1": "MA0099.3_AP1", ap1: "MA0099.3_AP1",
      ets1: "MA0098.3_ETS1", sp1: "MA0079.5_SP1", tata: "MA0108.2_TBP_TATA",
      tbp: "MA0108.2_TBP_TATA", ctcf: "MA0139.1_CTCF", yy1: "MA0095.3_YY1", nrf1: "MA0506.2_NRF1"
    }};
    function parsePromptClient(prompt) {{
      const lower = prompt.toLowerCase();
      const cellMap = {{
        k562: "K562", erythroid: "K562", erythroblast: "K562", blood: "K562",
        hepg2: "HepG2", liver: "HepG2", hepatocyte: "HepG2",
        sknsh: "SKNSH", "sk-n-sh": "SKNSH", neuronal: "SKNSH", neural: "SKNSH"
      }};
      let target_cell = "HepG2";
      const suppress_cells = [];
      for (const [alias, canon] of Object.entries(cellMap)) {{
        const supRe = new RegExp(`(?:without|avoid|no|suppress|low|silent\\\\s+in)[^.;]*\\\\b${{alias}}`);
        if (supRe.test(lower)) {{
          if (!suppress_cells.includes(canon)) suppress_cells.push(canon);
        }} else if (lower.includes(alias)) {{
          target_cell = canon;
        }}
      }}
      if (lower.includes("specific") || lower.includes("only")) {{
        for (const c of mpraCells) {{
          if (c !== target_cell && !suppress_cells.includes(c)) suppress_cells.push(c);
        }}
      }}
      const filteredSuppress = suppress_cells.filter(c => c !== target_cell);
      const gcM = lower.match(/(\\d{{2}})\\s*%\\s*gc|gc\\s*(?:around|near|of|~)?\\s*(\\d{{2}})\\s*%/);
      const target_gc = gcM ? Math.min(0.85, Math.max(0.15, parseInt(gcM[1] || gcM[2], 10) / 100.0)) : null;
      const requested_motifs = [];
      for (const [k, v] of Object.entries(motifMap)) {{
        if (lower.includes(k) && !requested_motifs.includes(v)) requested_motifs.push(v);
      }}
      return {{
        mode: "cell_type_mpra",
        target_cell,
        suppress_cells: filteredSuppress,
        target_gc,
        requested_motifs,
        parser_backend: "browser_rules"
      }};
    }}

    const cd = DATA.celltype_design;
    const liveIn = document.getElementById("livePromptInput");
    const liveOut = document.getElementById("liveSchemaOut");
    const keyIn = document.getElementById("groqKeyInput");
    const llmBtn = document.getElementById("llmParseBtn");
    liveIn.value = cd.design_spec.prompt;
    try {{
      const savedKey = localStorage.getItem("regulens_groq_key");
      if (savedKey) keyIn.value = savedKey;
    }} catch (e) {{}}

    const renderSchema = () => {{ liveOut.textContent = JSON.stringify(parsePromptClient(liveIn.value), null, 2); }};
    liveIn.addEventListener("input", renderSchema);
    renderSchema();

    llmBtn.addEventListener("click", async () => {{
      const apiKey = keyIn.value.trim();
      if (!apiKey) {{
        renderSchema();
        return;
      }}
      try {{ localStorage.setItem("regulens_groq_key", apiKey); }} catch (e) {{}}
      llmBtn.disabled = true;
      llmBtn.textContent = "Parsing with Groq...";
      try {{
        const sysMsg = 'Extract regulatory DNA design constraints as strict JSON with keys: target_cell ("K562"|"HepG2"|"SKNSH"), suppress_cells (list of those), target_gc (float 0.15-0.85 or null), requested_motifs (list of motif names like HNF4A, ETS1, FOXA1, GATA1, REST, AP-1, SP1, TBP, CTCF, YY1, NRF1), avoid_motifs (list of motif names). Output JSON only.';
        const resp = await fetch("https://api.groq.com/openai/v1/chat/completions", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json", "Authorization": `Bearer ${{apiKey}}` }},
          body: JSON.stringify({{
            model: "openai/gpt-oss-20b",
            response_format: {{ type: "json_object" }},
            temperature: 0.0,
            messages: [{{ role: "system", content: sysMsg }}, {{ role: "user", content: liveIn.value }}]
          }})
        }});
        if (!resp.ok) throw new Error(`HTTP ${{resp.status}}`);
        const data = await resp.json();
        const parsed = JSON.parse(data.choices[0].message.content);
        const mappedMotifs = (parsed.requested_motifs || []).map(m => motifMap[String(m).toLowerCase().trim()] || m);
        liveOut.textContent = JSON.stringify({{
          mode: "cell_type_mpra",
          target_cell: parsed.target_cell,
          suppress_cells: parsed.suppress_cells || [],
          target_gc: parsed.target_gc ?? null,
          requested_motifs: mappedMotifs,
          avoid_motifs: parsed.avoid_motifs || [],
          parser_backend: "llm_groq:openai/gpt-oss-20b"
        }}, null, 2);
      }} catch (err) {{
        const fb = parsePromptClient(liveIn.value);
        fb.llm_error = String(err);
        liveOut.textContent = JSON.stringify(fb, null, 2);
      }} finally {{
        llmBtn.disabled = false;
        llmBtn.textContent = "Parse with Groq LLM";
      }}
    }});

    const cSeq = cd.designed_sequence;
    const cMeta = {{}};
    cd.edits.forEach(e => {{
      if (e.type === "motif_insertion") {{
        for (let k = e.pos; k < e.pos + e.inserted.length; k++) {{
          cMeta[k] = `Motif Insertion: ${{e.tf_name}} (${{e.motif_id}}) | span=${{e.pos}}..${{e.pos + e.inserted.length - 1}} | seq=${{e.inserted}} | HepG2 log2FC=${{e.target_log2fc.toFixed(4)}}`;
        }}
      }} else {{
        cMeta[e.pos] = `ISM Point Mutation (Step ${{e.step}}): ${{e.change}} @ pos ${{e.pos}} | HepG2 log2FC=${{e.target_log2fc.toFixed(4)}}`;
      }}
    }});
    const cellDiffEl = document.getElementById("cellSeqDiff");
    const cellLensEl = document.getElementById("cellSeqLens");
    cellDiffEl.innerHTML = cSeq.split("").map((ch, idx) => {{
      if (cMeta[idx]) {{
        return `<span class="mut" data-pos="${{idx}}" style="cursor:pointer;">${{ch}}</span>`;
      }}
      return `<span data-pos="${{idx}}">${{ch}}</span>`;
    }}).join("");

    cellDiffEl.addEventListener("mouseover", (ev) => {{
      const pos = ev.target && ev.target.dataset && ev.target.dataset.pos;
      if (pos === undefined) return;
      const idx = parseInt(pos, 10);
      if (cMeta[idx]) {{
        cellLensEl.textContent = `[pos ${{idx}} bp] ${{cMeta[idx]}} | Overall IG Motif Enrichment: ${{cd.ig_verification.fold_enrichment_over_uniform}}x`;
      }} else {{
        cellLensEl.textContent = `[pos ${{idx}} bp] Unmodified seed base '${{cSeq[idx]}}' | Target: ${{cd.design_spec.target_cell}} (+${{cd.delta_target_log2fc.toFixed(4)}} Δlog2FC)`;
      }}
    }});

    document.getElementById("downloadFastaBtn").addEventListener("click", () => {{
      const header = `>ReguLens_HepG2_Designed_Enhancer_200bp | target=${{cd.design_spec.target_cell}} | delta_log2FC=+${{cd.delta_target_log2fc}} | margin=+${{cd.specificity_margin}} | GC=${{(cd.final_gc*100).toFixed(1)}}% | IG_enrichment=${{cd.ig_verification.fold_enrichment_over_uniform}}x`;
      const fasta = `${{header}}\\n${{cSeq}}\\n`;
      const blob = new Blob([fasta], {{ type: "text/plain;charset=utf-8" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "ReguLens_HepG2_Designed_Enhancer.fasta";
      a.click();
      URL.revokeObjectURL(url);
    }});

    // Searchable JASPAR Motif Explorer
    const jSearch = document.getElementById("jasparSearchInput");
    const jClass = document.getElementById("jasparClassSelect");
    const jSort = document.getElementById("jasparSortSelect");
    const jWrap = document.getElementById("jasparTableWrap");
    function renderJasparTable() {{
      const rows = (DATA.jaspar && DATA.jaspar[jClass.value]) ? [...DATA.jaspar[jClass.value]] : [];
      const q = (jSearch.value || "").toLowerCase().trim();
      const filtered = rows.filter(r => !q || String(r.tf_name).toLowerCase().includes(q));
      const sortKey = jSort.value;
      filtered.sort((a, b) => sortKey === "odds_ratio" ? (b[sortKey] - a[sortKey]) : (a[sortKey] - b[sortKey]));
      if (!filtered.length) {{
        jWrap.innerHTML = `<p style="color:var(--muted); font-size:0.85rem;">No matching JASPAR motifs found.</p>`;
        return;
      }}
      const bodyRows = filtered.map(r => `<tr>
        <td style="padding:6px 8px; border-bottom:1px solid var(--border);"><strong>${{r.tf_name}}</strong></td>
        <td style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">${{r.fg_hits}}</td>
        <td style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">${{r.bg_hits}}</td>
        <td style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">${{Number(r.odds_ratio).toFixed(2)}}x</td>
        <td style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">${{Number(r.p_value).toExponential(2)}}</td>
        <td style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">${{Number(r.fdr_q).toFixed(3)}}</td>
      </tr>`).join("");
      jWrap.innerHTML = `<table style="width:100%; border-collapse:collapse; font-size:0.84rem;">
        <thead><tr style="background:var(--surface-alt); text-align:left;">
          <th style="padding:6px 8px; border-bottom:1px solid var(--border);">TF Motif</th>
          <th style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">FG Hits</th>
          <th style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">BG Hits</th>
          <th style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">Odds Ratio</th>
          <th style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">p-value</th>
          <th style="padding:6px 8px; border-bottom:1px solid var(--border); text-align:right;">FDR q</th>
        </tr></thead><tbody>${{bodyRows}}</tbody></table>`;
    }}
    jSearch.addEventListener("input", renderJasparTable);
    jClass.addEventListener("change", renderJasparTable);
    jSort.addEventListener("change", renderJasparTable);
    renderJasparTable();

    // Generative Baselines Metric Switcher
    document.querySelectorAll(".gb-metric-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        window.__gbMetricMode = btn.dataset.metric;
        document.querySelectorAll(".gb-metric-btn").forEach(b => b.style.opacity = b === btn ? "1" : "0.65");
        window.renderGenBaselines(window.__gbMetricMode);
      }});
    }});
  </script>
</body>
</html>
"""
    out_path = ROOT / "docs" / "index.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated interactive HTML dashboard at {out_path}")


if __name__ == "__main__":
    main()
