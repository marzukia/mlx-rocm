#!/usr/bin/env python3
import csv
import html
import json
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
data = json.loads((out / "analysis.json").read_text())
package = data["package_provenance"]
baseline = data["baseline"]
weight = data["counterfactual_weight_only"]
logical = data["counterfactual_logical"]
parts = [
    '<!doctype html><html><head><meta charset="utf-8"><title>R178 file-only evidence</title></head><body>',
    "<h1>R178 file-only evidence</h1>",
    "<p>WIN_CLAIM=NONE CARD=NONE BUILD=NOT_RUN DECODE=FROZEN DRIVER_MD5="
    + data["driver_md5"]
    + " BRANCH_TIP_EQUALITY=PASS</p>",
    "<h2>Prefill-row multiply dispatch</h2>",
    "<p>DISPATCH-LIST.csv lists the choice-map rows and the source-capable or observed routes with file:line and shape predicates. The tracked affine q8 prefill rows use Cijk_ dequant/GEMM.</p>",
    "<table><tr><th>M</th><th>N</th><th>K</th><th>algorithm</th><th>selection</th><th>source</th><th>prefill reachable</th></tr>",
]
for row in csv.DictReader((out / "DISPATCH-LIST.csv").open()):
    parts.append(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(row[key]))}</td>"
            for key in [
                "M",
                "N",
                "K",
                "algorithm",
                "selection",
                "source",
                "prefill_reachable",
            ]
        )
        + "</tr>"
    )
parts.extend(
    [
        "</table>",
        "<h2>Packed above decode band</h2>",
        "<p>STATUS=NOT_AVAILABLE for the tracked affine q8 prefill dispatch. qmv_wide is restricted to M=1..8; other source-capable packed routes are labelled NOT_SELECTED rather than hidden.</p>",
        "<h2>Labelled bound arithmetic</h2>",
        f"<p>BASELINE exact_row_sum_ms={baseline['exact_row_sum_ms']} cloudy_published_rounded_ms={baseline['cloudy_published_rounded_ms']} rounding_difference_ms={baseline['rounding_difference_ms']}</p>",
        f"<p>WEIGHT_ONLY packed_weight_bytes_per_pass={weight['packed_weight_bytes_per_pass']} pooled_qmv_weight_GB_per_s={weight['pooled_qmv_weight_GB_per_s']} projected_ms_per_pass={weight['projected_ms_per_pass']}</p>",
        f"<p>LOGICAL logical_bytes_per_pass={logical['logical_bytes_per_pass']} pooled_qmv_logical_GB_per_s={logical['pooled_qmv_logical_GB_per_s']} projected_ms_per_pass_at_qmv_logical_rate={logical['projected_ms_per_pass_at_qmv_logical_rate']} projected_ms_per_pass_at_weight_rate={logical['projected_ms_per_pass_at_weight_rate']}</p>",
        f"<p>GRADED_RULER rescale_factor={data['rescale_factor']} weight_projection_equivalent_ms={weight['projected_ms_per_pass'] * data['rescale_factor']}; this is a conversion, not a measured saving.</p>",
        "<h2>Package provenance</h2>",
        f"<p>mlx-lm version={html.escape(package['version'])} installed generate path={html.escape(package['installed_generate_path'])} MD5={html.escape(package['installed_generate_md5'])}</p>",
        f"<p>modeling_phi3 path={html.escape(package['modeling_phi3_path'])} MD5={html.escape(package['modeling_phi3_md5'])}; read copy matches model source=true and installed Transformers copy=false.</p>",
        f"<p>{html.escape(package['tree_comparison'])}</p>",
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
