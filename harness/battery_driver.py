#!/usr/bin/env python3
"""The canonical battery driver (the stamp order, 12-18 cloudy ruling: the
battery driver records the wheel md5 + build fingerprint per run from now
on - a branch item, not a PR). One face per process (the battery
discipline, no GPU overlap): the real gauntlet entry, gate1 (both rungs)
+ gate2 (both legs) + gate3 (the scenarios). The per-run stamp: the wheel
version + the md5 of the installed libmlx.so (the binary that actually
ran) + the build fingerprint (the repo commit + dirty state). The
per-process peak memory rides the wheel's atexit dump.

argv: model_id model_src out_dir
"""
import json, sys, os, time, hashlib
import importlib.metadata as m
import subprocess

def wheel_stamp(repo_dir="/home/andryo/mlx-rocm"):
    v = m.version("mlx")
    so = None
    try:
        import mlx
        so = os.path.join(os.path.dirname(mlx.__file__), "lib", "libmlx.so")
    except Exception:
        pass
    md5 = "so-not-found"
    if so and os.path.exists(so):
        with open(so, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
    commit = "unknown"
    try:
        c = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir
        ).decode().strip()
        d = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_dir
        ).decode().strip()
        commit = c + ("+dirty" if d else "+clean")
    except Exception:
        pass
    return {"wheel": v, "wheel_md5": md5, "build_fingerprint": commit}

def main():
    sys.path.insert(0, "/home/andryo/mlx-rocm/harness")
    os.chdir("/home/andryo/mlx-rocm")
    import run as R

    model_id, model_src = sys.argv[1], sys.argv[2]
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "/tmp/battery"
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
    g1 = R.gate1(model, tok, model_id, 512, set_pin=False, chat=True,
                 lengths={"id128": 128, "idfull": None})
    g2 = R.gate2(model, tok, model_id, full_ids, 512, 3)
    r3 = R.gate3(model, tok, entry, g.get("scenario_max_tokens", 1024), md)
    out = {
        "model_id": model_id,
        "entry": entry,
        "load_s": round(load_s, 1),
        "stamp": wheel_stamp(),
        "streams": streams,
        "gate1": g1,
        "gate2": {k: g2[k] for k in ("prefill_tokens", "prefill_tok_s", "decode_tok_s",
                "ms_per_step", "prefill_walls", "full_walls", "ok",
                "baseline_state") if k in g2},
        "gate3": r3,
    }
    json.dump(out, open(os.path.join(out_dir, model_id + ".json"), "w"), indent=1)
    print("BATTERY-FACE-DONE " + model_id + " prefill=" + str(g2["prefill_tok_s"]) + " tok/s decode=" + str(g2["decode_tok_s"]) + " tok/s", flush=True)

if __name__ == "__main__":
    main()
