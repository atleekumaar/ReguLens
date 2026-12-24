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
        "celltype_design": _read_json(ROOT / "results" / "metrics" / "celltype_nl_design_example.json"),
        "batch_design": _read_json(ROOT / "results" / "metrics" / "batch_design_eval.json"),
        "nt_v2_50m": {
            "frozen": {"params": 53670000, "vram_mb": 466.46, "macro_f1": 0.6624, "auroc": 0.8452},
            "finetuned": {"params": 53670000, "vram_mb": 551.84, "macro_f1": 0.6660, "auroc": 0.8493},
        },
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ReguLens — Interactive Research Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f7f9fc; color: #1f2937; }}
    header {{ background: #0f172a; color: #f8fafc; padding: 24px 32px; }}
    header h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
    header p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
    .container {{ max-width: 1200px; margin: 24px auto; padding: 0 20px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .card {{ background: #fff; border-radius: 10px; padding: 16px 18px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
    .card .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
    .card .val {{ font-size: 24px; font-weight: 700; margin-top: 6px; color: #0f172a; }}
    .card .sub {{ font-size: 12px; color: #16a34a; margin-top: 4px; }}
    .panel {{ background: #fff; border-radius: 10px; padding: 20px; margin-bottom: 22px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
    .panel h2 {{ margin-top: 0; font-size: 18px; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; }}
    .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; }}
    .seq-box {{ font-family: monospace; font-size: 12px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; word-break: break-all; line-height: 1.7; }}
    .mut {{ background: #bbf7d0; color: #14532d; font-weight: 700; padding: 1px 2px; border-radius: 2px; }}
    .note {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px 14px; font-size: 13px; border-radius: 4px; }}
  </style>
</head>
<body>
  <header>
    <h1>ReguLens — Interactive Regulatory DNA Research Dashboard</h1>
    <p>Human GRCh38 (300 bp) | Chromosome-Disjoint Evaluation | XAI &amp; NL-Guided Sequence Design | Kaggle GPU Verified</p>
  </header>

  <div class="container">
    <div class="cards">
      <div class="card"><div class="label">Dataset Scale</div><div class="val">63,507</div><div class="sub">Non-overlapping 300-bp GRCh38 seqs</div></div>
      <div class="card"><div class="label">Best Test Macro-F1</div><div class="val">0.6685</div><div class="sub">hybrid_transformer (0.6892±0.0120 3-seed)</div></div>
      <div class="card"><div class="label">vs. NT-v2-50M (53.67M)</div><div class="val">252× smaller</div><div class="sub">Matches fine-tuned NT (0.6660 F1)</div></div>
      <div class="card"><div class="label">10-Fold LOCO-CV</div><div class="val">0.6671 ± 0.0088</div><div class="sub">AUROC 0.8360 ± 0.0069 (chr1–22+X)</div></div>
      <div class="card"><div class="label">Wet-Lab MPRA (Fine-Tuned)</div><div class="val">r = 0.6147</div><div class="sub">K562/HepG2/SKNSH (up from 0.1747)</div></div>
      <div class="card"><div class="label">Cell-Type Specificity</div><div class="val">0.8049</div><div class="sub">HepG2 vs K562 AUROC (n=2,315)</div></div>
      <div class="card"><div class="label">Cell-Type NL Design</div><div class="val">4.82× IG</div><div class="sub">+4.16 HepG2 log2FC (+1.06 margin)</div></div>
      <div class="card"><div class="label">Ensemble NL Design</div><div class="val">5.17× IG</div><div class="sub">Dinucleotide JSD 0.00288 (n=20)</div></div>
    </div>

    <div class="grid2">
      <div class="panel"><h2>1. Model Efficiency Pareto (Params vs. Macro-F1)</h2><div id="paretoChart" style="height:340px;"></div></div>
      <div class="panel"><h2>2. Per-Class Test F1 Breakdown</h2><div id="perClassChart" style="height:340px;"></div></div>
    </div>

    <div class="grid2">
      <div class="panel"><h2>3. Unseen Chromosome Generalization</h2><div id="chromChart" style="height:340px;"></div></div>
      <div class="panel"><h2>4. Calibration ECE (Before vs. After Temp Scaling)</h2><div id="eceChart" style="height:340px;"></div></div>
    </div>

    <div class="panel">
      <h2>5. Cross-Model JASPAR Motif Hypotheses (Top-2 IG Windows, n=60)</h2>
      <div id="motifChart" style="height:360px;"></div>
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
        <h2>7. Cell-Type MPRA Oracle (K562, HepG2, SK-N-SH)</h2>
        <div id="mpraChart" style="height:340px;"></div>
        <div class="note"><strong>Zero-Shot &rarr; Fine-Tuned:</strong> Fine-tuning <code>hybrid_transformer</code> (200 bp) on 200K <code>malinois-mpra-regression</code> sequences boosts held-out test correlation from <code>r=0.1747</code> to <code>r=0.6147</code> and achieves <strong>0.8049 AUROC</strong> on HepG2-vs-K562 differential elements.</div>
      </div>
      <div class="panel">
        <h2>8. Cell-Type NL Design: HepG2-Specific Enhancer</h2>
        <div id="cellDesignChart" style="height:340px;"></div>
        <div class="note"><strong>IG Motif Verification:</strong> Inserted <code>HNF4A</code> + <code>ETS1</code> motifs capture <strong>43.39%</strong> of positive HepG2 Integrated Gradients attribution (<strong>4.82&times;</strong> uniform), with +1.0568 HepG2-vs-K562 margin.</div>
      </div>
    </div>

    <div class="panel">
      <h2>9. Live Natural-Language Constraint Parser (Groq LLM + Browser Fallback) &amp; Sequence Diff</h2>
      <p>Enter any biological prompt below. Optionally paste a <strong>Groq API Key</strong> (stored only in your browser's <code>localStorage</code>, never sent to our repo) to parse complex biological synonyms with <code>openai/gpt-oss-20b</code>, or use the built-in browser parser:</p>
      <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
        <input id="groqKeyInput" type="password" placeholder="Optional: Groq API Key (gsk_...) for live LLM parsing" style="flex:1; min-width:240px; padding:9px 12px; font-size:13px; border:1px solid #cbd5e1; border-radius:8px;" />
        <button id="llmParseBtn" type="button" style="padding:9px 16px; font-size:13px; font-weight:600; background:#2563eb; color:#fff; border:none; border-radius:8px; cursor:pointer;">Parse with Groq LLM</button>
      </div>
      <input id="livePromptInput" type="text" style="width:100%; padding:10px 12px; font-size:14px; border:1px solid #cbd5e1; border-radius:8px; margin-bottom:12px; box-sizing:border-box;" />
      <pre id="liveSchemaOut" style="background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; font-size:12px; overflow-x:auto;"></pre>
      <p><strong>Designed Cell-Type Sequence (200 bp, HepG2 HNF4A/ETS1 motifs + ISM edits highlighted):</strong></p>
      <div id="cellSeqDiff" class="seq-box"></div>
    </div>
  </div>

  <script>
    const DATA = {json.dumps(payload)};
    const models = ["scgram_cnn", "lightweight_cnn", "hybrid_transformer"];
    const colors = ["#1f77b4", "#2ca02c", "#ff7f0e"];

    // 1. Pareto (including NT-v2-50M foundation baselines)
    const paretoModels = [...models, "NT-v2-50M (frozen)", "NT-v2-50M (fine-tuned)"];
    const paretoX = [...models.map(m => DATA.phase4.models[m].n_params), DATA.nt_v2_50m.frozen.params, DATA.nt_v2_50m.finetuned.params];
    const paretoY = [...models.map(m => DATA.phase4.models[m].test.macro_f1), DATA.nt_v2_50m.frozen.macro_f1, DATA.nt_v2_50m.finetuned.macro_f1];
    const paretoVram = [...models.map(m => DATA.phase4.models[m].peak_memory_mb), DATA.nt_v2_50m.frozen.vram_mb, DATA.nt_v2_50m.finetuned.vram_mb];
    const paretoColors = [...colors, "#9467bd", "#8c564b"];
    Plotly.newPlot("paretoChart", [{{
      x: paretoX,
      y: paretoY,
      text: paretoModels.map((m, i) => `${{m}}<br>Params: ${{paretoX[i].toLocaleString()}}<br>VRAM: ${{paretoVram[i]}} MB<br>Macro-F1: ${{paretoY[i].toFixed(4)}}`),
      mode: "markers+text",
      textposition: "top center",
      hoverinfo: "text",
      marker: {{ size: paretoVram.map(v => Math.max(12, v * 0.08)), color: paretoColors }}
    }}], {{
      xaxis: {{ type: "log", title: "Trainable / Total Parameters (log)" }},
      yaxis: {{ title: "Held-Out Test Macro-F1", range: [0.635, 0.685] }},
      margin: {{ t: 20, r: 20, b: 50, l: 55 }}
    }}, {{ responsive: true }});

    // 2. Per-class F1
    const classes = ["background", "promoter", "enhancer"];
    Plotly.newPlot("perClassChart", models.map((m, i) => ({{
      x: classes,
      y: classes.map(c => DATA.phase4.models[m].test.per_class[c]["f1-score"]),
      name: m,
      type: "bar",
      marker: {{ color: colors[i] }}
    }})), {{
      barmode: "group",
      yaxis: {{ title: "Test F1-Score", range: [0, 0.9] }},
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
      barmode: "group",
      yaxis: {{ title: "Macro-F1", range: [0, 0.8] }},
      margin: {{ t: 20, r: 20, b: 40, l: 55 }}
    }}, {{ responsive: true }});

    // 4. ECE
    Plotly.newPlot("eceChart", [
      {{ x: models, y: models.map(m => DATA.phase6.models[m].test_ece_before), name: "Before Temp Scaling", type: "bar", marker: {{ color: "#d62728" }} }},
      {{ x: models, y: models.map(m => DATA.phase6.models[m].test_ece_after), name: "After Temp Scaling", type: "bar", marker: {{ color: "#1f77b4" }} }}
    ], {{
      barmode: "group",
      yaxis: {{ title: "Expected Calibration Error" }},
      margin: {{ t: 20, r: 20, b: 40, l: 55 }}
    }}, {{ responsive: true }});

    // 5. Motif enrichment heatmap (hybrid_transformer)
    const motifNames = ["SP1 (GC-box)", "ETS1", "AP-1 (FOS::JUN)", "YY1", "TBP (TATA-box)", "NRF1"];
    Plotly.newPlot("motifChart", [{{
      z: classes.map(c => motifNames.map(mt => DATA.xai.class_motif_counts.hybrid_transformer[c][mt] || 0)),
      x: motifNames,
      y: classes,
      type: "heatmap",
      colorscale: "YlGnBu"
    }}], {{
      margin: {{ t: 20, r: 20, b: 70, l: 90 }}
    }}, {{ responsive: true }});

    // 6. NL Design trajectory + sequence highlight
    const trajX = ["Seed", ...DATA.design.edits.map(e => e.type === "motif_insertion" ? e.tf_name.split(" ")[0] : `ISM ${{e.step}}`)];
    const trajY = [DATA.design.initial_probs.enhancer, ...DATA.design.edits.map(e => e.target_prob)];
    Plotly.newPlot("designChart", [{{
      x: trajX, y: trajY, mode: "lines+markers", line: {{ width: 3, color: "#1f77b4" }}, marker: {{ size: 8 }}
    }}], {{
      yaxis: {{ title: "P(enhancer)", range: [0.45, 0.9] }},
      margin: {{ t: 20, r: 20, b: 60, l: 55 }}
    }}, {{ responsive: true }});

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

    // 7. MPRA Fine-Tuned Cell-Type Performance
    const mpraCells = ["K562", "HepG2", "SKNSH"];
    const mpraPearson = mpraCells.map(c => DATA.mpra_finetune.test_metrics.per_cell[c].pearson_r);
    const mpraSpearman = mpraCells.map(c => DATA.mpra_finetune.test_metrics.per_cell[c].spearman_r);
    Plotly.newPlot("mpraChart", [
      {{ x: mpraCells, y: mpraPearson, name: "Test Pearson r", type: "bar", marker: {{ color: "#2563eb" }} }},
      {{ x: mpraCells, y: mpraSpearman, name: "Test Spearman rho", type: "bar", marker: {{ color: "#16a34a" }} }}
    ], {{
      barmode: "group",
      yaxis: {{ title: "Correlation (n=25,000 test)", range: [0, 0.8] }},
      margin: {{ t: 20, r: 20, b: 40, l: 55 }}
    }}, {{ responsive: true }});

    // 8. Cell-Type NL Design Before vs After
    const cd = DATA.celltype_design;
    Plotly.newPlot("cellDesignChart", [
      {{ x: mpraCells, y: mpraCells.map(c => cd.initial_log2fc[c]), name: "Initial Seed", type: "bar", marker: {{ color: "#94a3b8" }} }},
      {{ x: mpraCells, y: mpraCells.map(c => cd.final_log2fc[c]), name: "Designed (HepG2-specific)", type: "bar", marker: {{ color: "#2563eb" }} }}
    ], {{
      barmode: "group",
      yaxis: {{ title: "Predicted MPRA log2FC" }},
      margin: {{ t: 20, r: 20, b: 40, l: 55 }}
    }}, {{ responsive: true }});

    // 9. Live Client-Side NL Constraint Parser + Optional Browser Groq LLM + 200-bp Cell-Type Seq Highlight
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
        for (const c of ["K562", "HepG2", "SKNSH"]) {{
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
    const cMut = new Set();
    cd.edits.forEach(e => {{
      if (e.type === "motif_insertion") {{
        for (let k = e.pos; k < e.pos + e.inserted.length; k++) cMut.add(k);
      }} else {{
        cMut.add(e.pos);
      }}
    }});
    document.getElementById("cellSeqDiff").innerHTML = cSeq.split("").map((ch, idx) => cMut.has(idx) ? `<span class="mut">${{ch}}</span>` : ch).join("");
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
