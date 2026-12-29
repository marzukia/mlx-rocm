#!/usr/bin/env python3
# ruff: noqa: SIM115
"""The canonical battery driver (the stamp order, 12-18 cloudy ruling: the
battery driver records the wheel md5 + build fingerprint per run - a branch
item, not a PR). H1 fix (12-18, the cloudy HOLD on the G2B clobber): the
campaigns run the repo driver by path (H2: no /tmp instrument copies -
the stamp had landed in a file that was not the instrument); the driver
self-locates (its own dir = the harness, the parent = the repo root), so
the SAME file serves every arm's checkout (the live tree and the 08eb49e7
tree); the per-run json is written to <out_dir>/<run_tag>.json (the
per-run cp - the shared-output clobber class is closed inside the driver,
no shell cp step); the per-run stdout line carries the stream digests +
the gate1 identity verdict + the binary stamp (the wheel version + the
md5 of the installed libmlx.so (the binary that actually ran) + the repo
commit/dirty state). One face per process (the battery discipline, no GPU
overlap): the real gauntlet entry, gate1 (both rungs) + gate2 (both legs)
+ gate3 (the scenarios). The per-process peak memory rides the wheel's
atexit dump ([rocm-alloc-stats] active_cache_peak).

argv: model_id model_src out_dir [run_tag]
"""

import hashlib
import importlib.metadata as m
import json
import os
import subprocess
import sys
import time


def _digest(ids):
    # The banked formula: sha256 of json.dumps(ids) (default separators),
    # first 16 hex chars - reproduces the G1/G1b digests
    # (f9b95614dc49a2de / 78d232572582f6d6) from the banked json.
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]


def wheel_stamp(repo_dir):
    v = m.version("mlx")
    so = None
    try:
        import mlx

        # mlx is a namespace-style package in this build (mlx.__file__ is
        # None): the package dir is __path__[0].
        so = os.path.join(mlx.__path__[0], "lib", "libmlx.so")
    except Exception:  # noqa: BLE001, S110
        pass
    md5 = "so-not-found"
    if so and os.path.exists(so):
        with open(so, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
    commit = "unknown"
    try:
        c = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir
            )
            .decode()
            .strip()
        )
        d = (
            subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir)
            .decode()
            .strip()
        )
        # The instrument itself (this file) is not a tree change: the g2
        # arm places the driver into the 08eb49e7 tree.
        lines = [
            l for l in d.splitlines() if l.split()[-1] != "harness/battery_driver.py"
        ]
        commit = c + ("+dirty" if lines else "+clean")
    except Exception:  # noqa: BLE001, S110
        pass
    # P7 (cloudy 12-18, the pre-flight): the fix wheel's provenance is
    # the libmlx digest + the generate.py md5 (the overlay is a
    # python-level change - the libmlx is untouched; the per-run stamp
    # carries both, so the off/on arms' provenance is on the record).
    gen = None
    try:
        import mlx_lm

        gen = os.path.join(os.path.dirname(mlx_lm.__file__), "generate.py")
    except Exception:  # noqa: BLE001, S110
        pass
    genmd5 = "gen-not-found"
    if gen and os.path.exists(gen):
        with open(gen, "rb") as f:
            genmd5 = hashlib.md5(f.read()).hexdigest()
    return {"wheel": v, "wheel_md5": md5, "build_fingerprint": commit, "genmd5": genmd5}


def _g1verdict(g1, length):
    row = next((r for r in g1 if r["length"] == length), None)
    if row is None:
        return "absent"
    if row["identity"] == "match":
        return "match"
    div = [f for f in row["failures"] if "diverged from pin at position" in f]
    if div:
        return "div@" + div[0].rsplit("position ", 1)[1]
    return row["identity"]


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "harness"))
    os.chdir(root)
    import run as R

    model_id, model_src = sys.argv[1], sys.argv[2]
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "/tmp/battery"
    run_tag = sys.argv[4] if len(sys.argv) > 4 else model_id
    os.makedirs(out_dir, exist_ok=True)
    g = json.loads((R.HERE / "gauntlet.json").read_text())
    entry = next(mm for mm in g["models"] if mm["id"] == model_id)
    t0 = time.time()
    model, tok, md = R.load_engine(model_src)
    load_s = time.time() - t0
    text = (R.BATTERY / "identity_prompt.txt").read_text()
    full_ids = R.encode(tok, text, chat=True)
    id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
    streams = {
        "id128": R.identity_run(model, tok, id128_prompt, 512),
        "idfull": R.identity_run(model, tok, full_ids, 512),
    }
    g1 = R.gate1(
        model,
        tok,
        model_id,
        512,
        set_pin=False,
        chat=True,
        lengths={"id128": 128, "idfull": None},
    )
    g2 = R.gate2(model, tok, model_id, full_ids, 512, 3)
    r3 = R.gate3(model, tok, entry, g.get("scenario_max_tokens", 1024), md)
    stamp = wheel_stamp(root)
    out = {
        "model_id": model_id,
        "entry": entry,
        "load_s": round(load_s, 1),
        "stamp": stamp,
        "streams": streams,
        "gate1": g1,
        "gate2": {
            k: g2[k]
            for k in (
                "prefill_tokens",
                "prefill_tok_s",
                "decode_tok_s",
                "ms_per_step",
                "prefill_walls",
                "full_walls",
                "ok",
                "baseline_state",
            )
            if k in g2
        },
        "gate3": r3,
    }
    # The per-run json (H1 i): a unique file per run - the clobber class
    # is closed inside the driver.
    json.dump(out, open(os.path.join(out_dir, run_tag + ".json"), "w"), indent=1)
    # The per-run stdout line (H1 ii + iii): the digests + the identity
    # verdict + the binary stamp.
    print(
        "BATTERY-RUN {} wheel={} libmlx_md5={} genmd5={} commit={} id128_sha={} "
        "idfull_sha={} gate1_id128={} gate1_idfull={} prefill={} tok/s "
        "decode={} tok/s load_s={}".format(
            run_tag,
            stamp["wheel"],
            stamp["wheel_md5"],
            stamp["genmd5"],
            stamp["build_fingerprint"],
            _digest(streams["id128"]),
            _digest(streams["idfull"]),
            _g1verdict(g1, "id128"),
            _g1verdict(g1, "idfull"),
            g2["prefill_tok_s"],
            g2["decode_tok_s"],
            round(load_s, 1),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
