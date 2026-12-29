#!/usr/bin/env python3
import csv
import html
import json
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
data = json.loads((out / "analysis.json").read_text())
package = data["package_provenance"]
parts = [
    '<!doctype html><html><head><meta charset="utf-8"><title>R177 file-only evidence</title></head><body>',
    "<h1>R177 file-only evidence</h1>",
    "<p>STATUS=INSTRUMENT_FINDING PARTITION_PUBLISHED=false WIN_CLAIM=NONE READ_C=RESTORED CARD=FROZEN DECODE=FROZEN BUILD=NOT_RUN</p>",
    "<p>The reference analyzer was rerun by repository path on unchanged traces. The original rc=2 and instrument-finding status are preserved.</p>",
    "<h2>Before and after function-matched buckets</h2>",
    "<table><tr><th>function</th><th>before reference ms</th><th>before ours ms</th><th>after reference ms</th><th>after ours ms</th><th>after excess ms</th><th>rescale factor</th><th>graded-ruler excess ms</th></tr>",
]
for row in csv.DictReader((out / "BEFORE-AFTER.csv").open()):
    parts.append(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(row[key]))}</td>"
            for key in [
                "function",
                "before_reference_ms",
                "before_ours_ms",
                "after_reference_ms",
                "after_ours_ms",
                "after_excess_ms",
                "rescale_factor",
                "graded_ruler_excess_ms",
            ]
        )
        + "</tr>"
    )
parts.extend(
    [
        "</table>",
        "<p>The after table is the audit-compatible symmetric correction. MAPPING-SENSITIVITY.csv separately preserves the complete R174 kernel-mapping sensitivity. No win claim is made.</p>",
        "<h2>Attention census</h2>",
        "<p>Every steady rep has 31 kernel_sdpa_flash_wmma launches at grid 3072x16x1 and 64 kernel_sdpav_1pass launches at grid 24576x1x1. The 64 vector launches are two 32-layer decode steps.</p>",
        "<p>Layer 31 is NOT_RUN_CACHE_ONLY_PRUNED with cost 0.0 s at /tmp/r177-model/mlx_lm_generate.py:452-461. Layers 0-30 have one fused prefill launch each.</p>",
        "<table><tr><th>rep</th><th>fused launches</th><th>vector launches</th><th>fused ms</th><th>vector ms</th></tr>",
    ]
)
for row in csv.DictReader((out / "ATTENTION-REPS.csv").open()):
    parts.append(
        "<tr>"
        + "".join(
            f"<td>{html.escape(row[key])}</td>"
            for key in [
                "rep",
                "fused_launches",
                "vector_launches",
                "fused_gpu_ms",
                "vector_gpu_ms",
            ]
        )
        + "</tr>"
    )
parts.extend(
    [
        "</table>",
        "<p>Full per-layer and per-rep rows are in ATTENTION-CENSUS.csv and ATTENTION-SUMMARY.csv.</p>",
        "<h2>Package provenance</h2>",
        f"<p>mlx-lm version={html.escape(package['version'])} installed generate path={html.escape(package['installed_generate_path'])} MD5={html.escape(package['installed_generate_md5'])}</p>",
        f"<p>modeling_phi3 path={html.escape(package['modeling_phi3_path'])} MD5={html.escape(package['modeling_phi3_md5'])}; read copy matches model source=true and installed Transformers copy=false.</p>",
        f"<p>{html.escape(package['tree_comparison'])}</p>",
        "<h2>Audit-card rule</h2>",
        "<p>Read (c) is restored. A differing field is named, the partition remains unpublished, and no win claim is made. Every graded-ruler figure carries rescale factor 0.6536.</p>",
        "</body></html>",
    ]
)
(out / "report.html").write_text("\n\n".join(parts) + "\n")
print(
    json.dumps(
        {
            "report": str(out / "report.html"),
            "bytes": (out / "report.html").stat().st_size,
        },
        sort_keys=True,
    )
)
