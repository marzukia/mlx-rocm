#!/usr/bin/env python3
"""R4937 finalize: recompute every figure from the raw absolutes.

Legs: window-A (1-token identity run wall, ms), battery decode
(512-token generation rep wall, ms), battery prefill
(generate_step prefill + 1 step, tok/s), MTP speculative
(256-token generation, tok/s, 255/(full-pre)). The untouched arm's
spread sets the bar. Percentages are cand - base over base; the
frozen-pin comparison is median - banked over banked.

Requested-n matches the loop definition: windowA = 2 arms x 5 rounds
x 7 faces = 70, battery = 70, MTP = 2 arms x 5 rounds x 3 k x 5
runs = 150. The window-A exactness gate (banked stream/tokens/
prompt/logits match, base-vs-cand stream/tokens/logits/prompt) and
the battery stream gate (base-vs-cand per face) are resolved before
any performance claim: the gated verdict only counts legs whose
full exactness gate passed (banked clearance including logits, per
the RULING-4805 audit fix).
"""

import json
import statistics
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
with open(sys.argv[2]) as banked_file:
    BANKED = json.load(banked_file)
MTP_ANCHORS = {1: 169.01, 2: 175.81, 3: 183.16}
ROUNDS = [1, 2, 3, 4, 5]
FACES = [
    "llama32-3b",
    "phi4-mini",
    "mistral-7b",
    "llama31-8b",
    "gemma-4-e4b",
    "qwen35-4b",
    "nemotron-e4b",
]


def load_json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def wa_stats(arm, face):
    """Per-round steady medians (reps 1-9) over the five rounds."""
    per_round = []
    steady_all = []
    gate_detail = {}
    banked = BANKED["faces"][face]
    for r in ROUNDS:
        d = load_json(OUT / f"{arm}-r{r}-wa" / face / f"{face}-unprofiled.json")
        if "error" in d:
            return {"error": d["error"]}
        records = d.get("reps", [])
        steady = [
            rec["wall_ms"]
            for rec in records
            if not rec.get("cold") and "error" not in rec
        ]
        if not steady:
            return {"error": "no steady reps"}
        per_round.append(statistics.median(steady))
        steady_all.extend(steady)
        g = d.get("output_gate", {})
        gate_detail[f"r{r}"] = {
            "stream_8": g.get("stream_sha") == banked["stream_8"],
            "tokens_8": g.get("generated_token_ids") == banked["tokens_8"],
            "logits_sha256": g.get("logits_sha256") == banked["logits_sha256"],
        }
    return {
        "median": statistics.median(per_round),
        "per_round_medians": per_round,
        "steady_min": min(steady_all),
        "steady_max": max(steady_all),
        "steady_n": len(steady_all),
        "gate_detail": gate_detail,
        "prompt_sha256": d.get("prompt_sha256"),
        "prompt_sha_match": d.get("prompt_sha256") == banked["prompt_sha256"],
        "stream_stable": d.get("stream_stable"),
    }


def wa_gate(arm, face):
    """One round's banked-gate fields for the exactness report."""
    d = load_json(OUT / f"{arm}-r1-wa" / face / f"{face}-unprofiled.json")
    if "error" in d:
        return {"error": d["error"]}
    g = d.get("output_gate", {})
    b = BANKED["faces"][face]
    return {
        "stream_8": g.get("stream_sha") == b["stream_8"],
        "tokens_8": g.get("generated_token_ids") == b["tokens_8"],
        "logits_sha256": g.get("logits_sha256") == b["logits_sha256"],
        "prompt_sha256": d.get("prompt_sha256") == b["prompt_sha256"],
    }


def wa_observed(arm, face):
    """Observed window-A values for a direct arm-to-arm comparison."""
    d = load_json(OUT / f"{arm}-r1-wa" / face / f"{face}-unprofiled.json")
    if "error" in d:
        return {"error": d["error"]}
    g = d.get("output_gate", {})
    return {
        "stream_8": g.get("stream_sha"),
        "tokens_8": g.get("generated_token_ids"),
        "logits_sha256": g.get("logits_sha256"),
        "prompt_sha256": d.get("prompt_sha256"),
    }


def bat_stats(arm, face, prompt_tokens):
    per_round = []
    steady_all = []
    prefill_all = []
    streams = set()
    valid_flags = []
    for r in ROUNDS:
        d = load_json(OUT / f"{arm}-r{r}-bat" / "raw" / f"{face}.json")
        if "error" in d:
            return {"error": d["error"]}
        reps = [
            rep
            for rep in d.get("reps", [])
            if not rep.get("cold") and rep.get("error") in (None, "none")
        ]
        if not reps:
            return {"error": "no steady reps"}
        per_round.append(statistics.median([rep["decode_wall_ms"] for rep in reps]))
        steady_all.extend(rep["decode_wall_ms"] for rep in reps)
        prefill_all.extend(
            prompt_tokens * 1000.0 / rep["prefill_wall_ms"] for rep in reps
        )
        streams.update(rep.get("stream_sha") for rep in reps)
        valid_flags.append(d.get("valid"))
    return {
        "decode_median": statistics.median(per_round),
        "per_round_medians": per_round,
        "steady_min": min(steady_all),
        "steady_max": max(steady_all),
        "steady_n": len(steady_all),
        "prefill_tok_s_median": statistics.median(prefill_all),
        "streams": sorted(s for s in streams if s),
        "valid": all(valid_flags),
    }


def mtp_stats(arm, k):
    # requested-n matches the loop: all five rounds (150), not three (90)
    vals = []
    streams = set()
    for r in ROUNDS:
        for j in range(1, 6):
            d = load_json(OUT / f"{arm}-r{r}-mtp-k{k}" / f"run{j}" / f"mtp-k{k}.json")
            if "error" in d or d.get("status") != "ok":
                continue
            vals.append(d["decode_tok_s"])
            streams.add(d["stream_sha"])
    if len(vals) < 5:
        return {"error": f"only {len(vals)} of 25 measured runs survived"}
    return {
        "median": statistics.median(vals),
        "n": len(vals),
        "min": min(vals),
        "max": max(vals),
        "streams": sorted(streams),
    }


result = {"faces": {}, "mtp": {}, "gates": {}}
gates = {
    "requested_n": {
        "windowA": 70,
        "battery": 70,
        "mtp": 150,
        "loop_definition": "2 arms x 5 rounds x 7 faces; 2 arms x 5 rounds x 3 k x 5 runs",
    },
    "wa_banked": {},
    "wa_exactness": {},
    "bat_stream": {},
    "mtp_stream": {},
}
for face in FACES:
    b = wa_stats("base", face)
    c = wa_stats("cand", face)
    bb = bat_stats("base", face, BANKED["faces"][face]["prompt_tokens"])
    bc = bat_stats("cand", face, BANKED["faces"][face]["prompt_tokens"])
    row = {"wa": {"base": b, "cand": c}, "battery": {"base": bb, "cand": bc}}
    if "error" not in b and "error" not in c:
        spread = b["steady_max"] - b["steady_min"]
        delta = (c["median"] - b["median"]) / b["median"] * 100
        row["wa"]["delta_pct"] = delta
        row["wa"]["bar_ms"] = spread
        pin = BANKED["faces"][face]["banked_wall_ms"]
        row["wa"]["vs_pin"] = {
            "banked_wall_ms": pin,
            "base_deficit_pct": (b["median"] - pin) / pin * 100,
            "cand_deficit_pct": (c["median"] - pin) / pin * 100,
            "cand_deficit_ms": c["median"] - pin,
        }
    if "error" not in bb and "error" not in bc:
        spread = bb["steady_max"] - bb["steady_min"]
        delta = (bc["decode_median"] - bb["decode_median"]) / bb["decode_median"] * 100
        row["battery"]["delta_pct"] = delta
        row["battery"]["bar_ms"] = spread
        row["battery"]["stream_match"] = (
            bb["streams"] == bc["streams"] and len(bb["streams"]) == 1
        )
        pre_delta = (
            (bc["prefill_tok_s_median"] - bb["prefill_tok_s_median"])
            / bb["prefill_tok_s_median"]
            * 100
        )
        row["battery"]["prefill_delta_pct"] = pre_delta
    result["faces"][face] = row
    # window-A exactness: banked match per arm, then base-vs-cand
    gb = wa_gate("base", face)
    gc = wa_gate("cand", face)
    gates["wa_banked"][face] = {"base": gb, "cand": gc}
    if "error" not in gb and "error" not in gc:
        ob = wa_observed("base", face)
        oc = wa_observed("cand", face)
        same = (
            "error" not in ob
            and "error" not in oc
            and all(
                ob[k] == oc[k]
                for k in ("stream_8", "tokens_8", "logits_sha256", "prompt_sha256")
            )
        )
        gates["wa_exactness"][face] = {
            "base_vs_cand_same": same,
            "base_banked_ok": all(
                gb[k]
                for k in ("stream_8", "tokens_8", "prompt_sha256", "logits_sha256")
            ),
            "cand_banked_ok": all(
                gc[k]
                for k in ("stream_8", "tokens_8", "prompt_sha256", "logits_sha256")
            ),
        }
    gates["bat_stream"][face] = row["battery"].get("stream_match")
    if "error" in row["battery"]["base"] or "error" in row["battery"]["cand"]:
        gates["bat_stream"][face] = None

for k in (1, 2, 3):
    b = mtp_stats("base", k)
    c = mtp_stats("cand", k)
    row = {"base": b, "cand": c}
    if "error" not in b and "error" not in c:
        delta = (c["median"] - b["median"]) / b["median"] * 100
        row["delta_pct"] = delta
        row["bar_tok_s"] = b["max"] - b["min"]
        row["vs_anchor"] = {
            "anchor_tok_s": MTP_ANCHORS[k],
            "base_pct_of_anchor": b["median"] / MTP_ANCHORS[k] * 100,
            "cand_pct_of_anchor": c["median"] / MTP_ANCHORS[k] * 100,
            "cand_deficit_tok_s": MTP_ANCHORS[k] - c["median"],
        }
        row["stream_match"] = b["streams"] == c["streams"] and len(b["streams"]) == 1
    result["mtp"][f"k{k}"] = row
    gates["mtp_stream"][f"k{k}"] = row.get("stream_match")

# pre-registered verdict branches: the untouched arm's spread sets the bar
gains, regressions = [], []
gated_gains, gated_regressions = [], []
for face, row in result["faces"].items():
    for leg in ("wa", "battery"):
        r = row[leg]
        if "delta_pct" not in r or "bar_ms" not in r:
            continue
        base_median = r["base"]["median"] if leg == "wa" else r["base"]["decode_median"]
        bar_pct = r["bar_ms"] / base_median * 100
        if r["delta_pct"] < -bar_pct:
            gains.append(f"{face}/{leg} {r['delta_pct']:+.3f}% < -bar {bar_pct:.3f}%")
        elif r["delta_pct"] > bar_pct:
            regressions.append(
                f"{face}/{leg} {r['delta_pct']:+.3f}% > +bar {bar_pct:.3f}%"
            )
        # gated: only count when the full exactness gate passed for
        # this leg (banked clearance including logits + base-vs-cand)
        if leg == "wa":
            ok = gates["wa_exactness"].get(face, {})
            ok = (
                ok.get("base_vs_cand_same")
                and ok.get("base_banked_ok")
                and ok.get("cand_banked_ok")
            )
        else:
            ok = gates["bat_stream"].get(face)
        if ok:
            if r["delta_pct"] < -bar_pct:
                gated_gains.append(
                    f"{face}/{leg} {r['delta_pct']:+.3f}% < -bar {bar_pct:.3f}%"
                )
            elif r["delta_pct"] > bar_pct:
                gated_regressions.append(
                    f"{face}/{leg} {r['delta_pct']:+.3f}% > +bar {bar_pct:.3f}%"
                )
for leg, row in result["mtp"].items():
    if "delta_pct" in row and "bar_tok_s" in row:
        bar_pct = row["bar_tok_s"] / row["base"]["median"] * 100
        if row["delta_pct"] < -bar_pct:
            gains.append(f"mtp/{leg} {row['delta_pct']:+.3f}% < -bar {bar_pct:.3f}%")
        elif row["delta_pct"] > bar_pct:
            regressions.append(
                f"mtp/{leg} {row['delta_pct']:+.3f}% > +bar {bar_pct:.3f}%"
            )
        if row.get("stream_match"):
            if row["delta_pct"] < -bar_pct:
                gated_gains.append(
                    f"mtp/{leg} {row['delta_pct']:+.3f}% < -bar {bar_pct:.3f}%"
                )
            elif row["delta_pct"] > bar_pct:
                gated_regressions.append(
                    f"mtp/{leg} {row['delta_pct']:+.3f}% > +bar {bar_pct:.3f}%"
                )
result["verdict"] = {
    "gains": gains,
    "regressions": regressions,
    "neutral": not gains and not regressions,
}
result["verdict_gated"] = {
    "gains": gated_gains,
    "regressions": gated_regressions,
    "neutral": not gated_gains and not gated_regressions,
}
result["gates"] = gates
out = OUT / "analysis.json"
out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result["verdict"], indent=2, sort_keys=True))
print(json.dumps(result["verdict_gated"], indent=2, sort_keys=True))
print("ANALYSIS-WRITTEN", out)
