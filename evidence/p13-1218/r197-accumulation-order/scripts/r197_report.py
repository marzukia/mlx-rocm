#!/usr/bin/env python3
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r197-accumulation-order"
analysis = json.loads((OUT / "analysis.json").read_text())
leg1 = json.loads((OUT / "leg1-verdict.json").read_text())
pair = analysis["pair"]
worst = pair["worst_element"]
ruling = analysis.get("ruling4275", {})
rows = [
    ("Ruling", ruling.get("record", "RULING 4274")),
    ("R197 status", analysis["status"]),
    ("Leg-1 verdict", leg1["verdict"]),
    ("Leg-2 verdict", analysis["verdict"]),
    ("Comparison", analysis["comparison_label"]),
    ("Moved variable", analysis["gates"]["moved_variable"]),
    ("Kernel identity changed", str(analysis["kernel_identity_changed"]).lower()),
    ("Posture read", analysis["reads"]["posture"]),
    ("Runs", "2/2 complete; fresh server process per run"),
    ("Token identity", analysis["gates"]["token_identity"]),
    ("No cache", analysis["gates"]["no_cache"]),
    ("Payload floor", analysis["gates"]["payload_floor"]),
    ("Analyzer firing", analysis["gates"]["analyzer_firing"]["status"]),
    (
        "Changed scores",
        f"{pair['changed_element_count']}/{pair['total_element_count']}",
    ),
    ("Maximum absolute delta", str(pair["max_abs_delta"])),
    ("Mean absolute delta", str(pair["mean_abs_delta"])),
    ("Worst element", json.dumps(worst, sort_keys=True)),
    (
        "Generated ids",
        f"C4={analysis['runs'][0]['generated_ids']}; C8={analysis['runs'][1]['generated_ids']}",
    ),
    ("Card attempt elapsed", f"{analysis['scope']['attempt_elapsed_s']:.6f} s"),
    (
        "Total including prior",
        f"{analysis['scope']['card_elapsed_s']:.6f} s; hard stop {analysis['scope']['hard_stop_s']} s",
    ),
    (
        "Scope",
        "decode=FROZEN; build=NOT_RUN; PR=NONE; merge=NONE; anchor=UNCHANGED; vLLM=UNTOUCHED",
    ),
]
items = "\n".join(
    f"<li><strong>{html.escape(k)}</strong>: {html.escape(v)}</li>" for k, v in rows
)
comparison_html = ""
basis_html = ""
if ruling:
    table = ruling["comparison_table"]
    body_rows = []
    for row in table["rows"]:
        body_rows.append(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(row[key]))}</td>"
                for key in (
                    "case",
                    "payload",
                    "mean_bfloat16_steps",
                    "worst_bfloat16_steps",
                    "elements_above_8",
                    "words_identical",
                )
            )
            + "</tr>"
        )
    comparison_html = (
        "<h2>RULING 4275 comparison</h2><table><tr><th>case</th><th>payload</th><th>mean bfloat16 steps</th>"
        "<th>worst bfloat16 steps</th><th>elements above 8</th><th>words identical</th></tr>"
        + "".join(body_rows)
        + "</table>"
    )
    basis_html = f"<p><strong>Basis:</strong> {html.escape(table['basis'])}</p>"
doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>R197 accumulation-order record</title></head><body><h1>R197 accumulation-order record</h1><p>Reference-only leg 1 and conditional leg 2. No speed sentence is published.</p><ul>{items}</ul>{comparison_html}{basis_html}<p>Evidence: evidence/p13-1218/r197-accumulation-order/. Raw response bytes and score arrays are banked with the record.</p></body></html>
"""
(OUT / "report.html").write_text(doc)
print(f"report={OUT / 'report.html'}")
