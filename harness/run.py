#!/usr/bin/env python3
"""Deterministic gauntlet for the mlx-rocm stack. Greedy only.

Gates (spec v0.1):
  gate1  validity   finite logits, token-stream sanity, pinned token identity
  gate2  speed      prefill tok/s, decode tok/s, ms/step (median of N measures)
  gate3  answers    10 scenarios, exact / contains matching
  gate-M manifest   with --trace-kernels: a real kernel inventory + driver block is MANDATORY
                    - unparsable/missing = FAIL, NO MERGE (no status-note fallback, op order 12-07)

Every run writes run-manifest-<model-id>.json and report.md under --out.
Same tree + same pinned model = same tokens, always.
"""
import argparse
import hashlib
import json
import glob
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BATTERY = HERE / "battery"
PINS = HERE / "pins"

SCENARIO_MAX_TOKENS = 1024  # qwen3 thinking phase needs headroom (uniform for all models); greedy = deterministic


GATE_FILES = [
    "harness/run.py",
    "harness/kernel_trace.py",
    "harness/gauntlet.json",
    "harness/battery/identity_prompt.txt",
    "harness/battery/needle_a.txt",
    "harness/battery/needle_b.txt",
    "harness/battery/scenarios.json",
    "scripts/pr_evidence.sh",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate_lock_check():
    """The gate is immovable: every run re-hashes the gate definition and
    fails the run if anything moved without a re-lock. Moving the goal posts
    is a detected condition, not a trust assumption."""
    lock_path = HERE / "gate_lock.json"
    if not lock_path.exists():
        return {"ok": True, "status": "no lock (pre-lock era)"}
    lock = json.loads(lock_path.read_text())
    state = lock.get("state", "pending_op_tap")
    if state != "active":
        return {"ok": True, "status": f"lock {state} - activates on op tap (tap regenerates hashes)"}
    mismatches = []
    for f, h in lock.get("files", {}).items():
        p = ROOT / f
        if not p.exists() or sha256_file(p) != h:
            mismatches.append(f)
    if mismatches:
        return {"ok": False, "status": f"goalposts moved without re-lock: {', '.join(mismatches)}"}
    return {"ok": True, "status": f"locked v{lock.get('version')} - gate hashes match"}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_dir_md5(model_dir: Path) -> dict:
    out = {}
    for p in sorted(model_dir.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(model_dir))] = md5_file(p)
    return out


# ---------------------------------------------------------------- engine
# Thin adapter over the built MLX+ROCm stack. The API surface lives here
# so an engine version bump touches one file.

def load_engine(model_src: str):
    from huggingface_hub import snapshot_download
    import mlx.core as mx
    import mlx_lm

    model_dir = Path(model_src)
    if not model_dir.is_dir():
        model_dir = Path(snapshot_download(model_src))
    model, tokenizer = mlx_lm.utils.load(str(model_dir))
    return model, tokenizer, model_dir


def encode(tokenizer, text, chat: bool):
    if chat:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True,
            tokenize=False,
        )
    return tokenizer.encode([text])[0]


# ---------------------------------------------------------------- gate 1

def finite_probe(model, tokenizer, n_tokens=64):
    import mlx.core as mx

    ids = encode(tokenizer, "The quick brown fox jumps over the lazy dog. " * 3, chat=False)
    ids = ids[:n_tokens]
    logits = model(mx.array([ids]))
    mx.eval(logits)
    ok = bool(mx.all(mx.isfinite(logits)).item())
    del logits
    return ok


DEGENERACY_MIN_DIVERSITY = 0.2  # <20% unique tokens over the long window = collapse (tunable)


def token_stream_sanity(ids, gen_tokens):
    """No early stop, no single-token loop (localized), no low-diversity collapse."""
    n = len(ids)
    if n < min(gen_tokens, 16):
        return [f"short output ({n} tokens, expected ~{gen_tokens})"]
    problems = []
    for i in range(n - 7):
        if ids[i] == ids[i + 1] == ids[i + 2] == ids[i + 3] == ids[i + 4] == ids[i + 5] == ids[i + 6] == ids[i + 7]:
            problems.append(f"single-token loop at position {i} (id {ids[i]})")
            break
    unique = len(set(ids))
    diversity = unique / n
    if diversity < DEGENERACY_MIN_DIVERSITY:
        problems.append(f"degenerate low-diversity output: {unique} unique / {n} tokens (diversity {diversity:.3f})")
    return problems


def identity_run(model, tokenizer, ids_prompt, gen_tokens):
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    out = mx.array(list(ids_prompt), dtype=mx.int32)
    return [int(tok) for tok, _ in generate_step(out, model, max_tokens=gen_tokens)]


def gate1(model, tokenizer, model_id, gen_tokens, set_pin=False, chat=False, lengths=None):
    """Length ladder (op order: 128 + full-length degeneracy tests). Each length
    gets its own stream pin; every length binds. A length-dependent regression
    that the single full-length run cannot see is caught by the ladder."""
    text = (BATTERY / "identity_prompt.txt").read_text()
    full_ids = encode(tokenizer, text, chat=chat)
    prompt_sha = hashlib.sha256(text.encode()).hexdigest()
    probe_failed = not finite_probe(model, tokenizer)
    results = []
    for idx, (name, length) in enumerate(lengths.items()):
        ids_prompt = full_ids if length is None else full_ids[:length]
        stream = identity_run(model, tokenizer, ids_prompt, gen_tokens)
        failures = []
        if probe_failed and idx == 0:
            failures.append("non-finite logits in probe forward")
        failures += token_stream_sanity(stream, gen_tokens)
        pin_path = PINS / f"{model_id}.{name}.json"
        identity = None
        if set_pin:
            PINS.mkdir(exist_ok=True)
            pin_path.write_text(json.dumps(
                {"model_id": model_id, "length": name, "prompt_tokens": len(ids_prompt),
                 "gen_tokens": gen_tokens, "prompt_sha": prompt_sha, "tokens": stream}, indent=0))
            identity = "pin set"
        elif pin_path.exists():
            pin = json.loads(pin_path.read_text())
            if pin["prompt_sha"] != prompt_sha:
                failures.append("identity prompt changed since pin (battery drift)")
            if pin.get("prompt_tokens") != len(ids_prompt):
                failures.append("identity length changed since pin (gate drift)")
            if pin["tokens"] != stream:
                n = 0
                for a, b in zip(pin["tokens"], stream):
                    if a != b:
                        break
                    n += 1
                failures.append(f"token stream diverged from pin at position {n}")
            identity = "match" if not failures else "MISMATCH"
        else:
            identity = "no pin (first run - operator approval needed to set)"
        results.append({"model_id": model_id, "length": name, "prefill_tokens": len(ids_prompt),
                        "identity": identity, "failures": failures, "ok": not failures})
    return results


# ---------------------------------------------------------------- gate 2

def gate2(model, tokenizer, model_id, prefill_ids, gen_tokens, n_measures):
    import mlx_lm

    pre_walls, full_walls = [], []
    identity_run(model, tokenizer, prefill_ids, 8)  # warmup, unmeasured
    for _ in range(n_measures):
        t0 = time.perf_counter()
        identity_run(model, tokenizer, prefill_ids, 1)
        pre_walls.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        identity_run(model, tokenizer, prefill_ids, gen_tokens)
        full_walls.append(time.perf_counter() - t0)

    prefill_med = statistics.median(pre_walls)
    full_med = statistics.median(full_walls)
    decode_wall = full_med - prefill_med
    decode_tokens = gen_tokens - 1
    result = {
        "model_id": model_id,
        "prefill_tokens": len(prefill_ids),
        "prefill_tok_s": round(len(prefill_ids) / prefill_med, 2),
        "decode_tok_s": round(decode_tokens / decode_wall, 2),
        "ms_per_step": round(1000.0 * decode_wall / decode_tokens, 3),
        "tok_per_step": 1.0,
        "prefill_walls": [round(w, 4) for w in pre_walls],
        "full_walls": [round(w, 4) for w in full_walls],
        "ok": decode_wall > 0,
    }
    baseline = PINS / f"{model_id}.speed.json"
    if baseline.exists():
        b = json.loads(baseline.read_text())
        d = result["decode_tok_s"] / b["decode_tok_s"]
        result["baseline_decode_tok_s"] = b["decode_tok_s"]
        result["vs_baseline"] = f"{(d - 1) * 100:+.1f}%"
        result["ok"] = result["ok"] and d >= 0.95 * b["decode_tok_s"]
    return result


# ---------------------------------------------------------------- gate 3

def gate3(model, tokenizer, gauntlet_entry):
    import mlx_lm

    scenarios = json.loads((BATTERY / "scenarios.json").read_text())
    needle = {
        "@NEEDLE_A@": (BATTERY / "needle_a.txt").read_text().strip(),
        "@NEEDLE_B@": (BATTERY / "needle_b.txt").read_text().strip(),
    }
    rows = []
    for s in scenarios:
        prompt = s["prompt"]
        for k, v in needle.items():
            prompt = prompt.replace(k, v)
        ids = encode(tokenizer, prompt, chat=gauntlet_entry["chat"])
        out = mlx_lm.generate(model, tokenizer, prompt=ids, max_tokens=SCENARIO_MAX_TOKENS)
        text = out.strip()
        specials = getattr(tokenizer, "all_special_tokens", None) or ["<end_of_turn>", "<start_of_turn>", "</s>", "<end>"]
        for sp in specials:
            text = text.replace(sp, " ")
        text = " ".join(text.split())
        want = s["expected"].strip().lower()
        if s["kind"] == "exact":
            passed = text.lower() == want
        else:
            passed = want in text.lower()
        rows.append({"id": s["id"], "passed": passed, "expected": s["expected"], "got": text[:200]})
    ok = all(r["passed"] for r in rows)
    return {"model_id": "", "ok": ok, "score": f"{sum(r['passed'] for r in rows)}/{len(rows)}", "rows": rows}


# ---------------------------------------------------------------- manifest

def git_state():
    def run(*a):
        return subprocess.run(a, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha = run("git", "rev-parse", "HEAD")
    dirty = bool(run("git", "status", "--porcelain"))
    return sha or "unknown", dirty


def loaded_libs():
    libs = {}
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 6 and parts[-1].startswith("/") and (".so" in parts[-1]):
                libs[parts[-1]] = True
    except OSError:
        pass
    out = {}
    for p in sorted(libs):
        try:
            out[p] = md5_file(Path(p))
        except OSError:
            out[p] = "unreadable"
    return out


def runtime_info():
    """Driver/runtime provenance for the manifest: what ROCm, what kernel
    driver, what GPU - recorded, never assumed."""
    def try_run(cmd, to=20):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=to).stdout.strip()
        except Exception:
            return ""
    info = {}
    for f in ("/opt/rocm/rocm_version.txt", "/opt/rocm/.info/version"):
        p = Path(f)
        if p.exists():
            info["rocm_version_file"] = f
            info["rocm_version"] = p.read_text().strip()
            break
    rmi = try_run(["rocminfo", "--version"])
    if rmi:
        info["rocminfo_version"] = rmi.splitlines()
    drv = try_run(["sh", "-c", "modinfo amdgpu 2>/dev/null | awk '/^version/{print $3; exit}'"])
    if drv:
        info["amdgpu_driver_version"] = drv
    else:
        info["amdgpu_driver_version"] = "unknown"
    fw = try_run(["sh", "-c", "ls /sys/kernel/firmware/amdgpu 2>/dev/null"])
    info["amdgpu_firmware_files"] = fw.splitlines() if fw else []
    try:
        info["gpu_targets"] = try_run(["rocm_agent_enumerator"]).splitlines()
    except Exception:
        info["gpu_targets"] = []
    info["clock_policy"] = "as-ran (unlocked)"
    return info


def _find_tracer():
    env = os.environ.get("ROCPROF_TRACER")
    if env:
        return env
    for cand in ("rocprof-sys-run", "rocprofv3"):
        p = shutil.which(cand)
        if p:
            return p
    hits = sorted(glob.glob("/opt/rcpsys/*/bin/rocprof-sys-run"))
    return hits[-1] if hits else None


def run_kernel_trace(model_dir, n_tokens=256):
    """Kernel dispatch inventory: one short generation under the box profiler.
    Returns {kernel_name: count}. Degrades to a status note, never a run failure.
    The speed gate runs UNtraced - this is evidence, not the measurement.
    Tracers: rocprof-sys-run (rocprofv3 successor) --flat-profile, or
    rocprofv3 --kernel-trace CSV. Box note: Ubuntu ROCm 7.2 debs ship only
    the v1/v2 profilers, both broken on this GPU class; the rocprof-sys
    bundle lives under /opt/rcpsys."""
    tracer = _find_tracer()
    if tracer is None:
        return {"_tracer": "none (no rocprof-sys-run / rocprofv3 found)"}
    with tempfile.TemporaryDirectory() as td:
        if tracer.endswith("rocprof-sys-run"):
            cmd = [tracer, "--flat-profile", "--device", "--output", td,
                   "--", sys.executable, str(HERE / "kernel_trace.py"),
                   str(model_dir), str(n_tokens)]
        else:
            cmd = [tracer, "--kernel-trace", "-o", td,
                   sys.executable, str(HERE / "kernel_trace.py"), str(model_dir), str(n_tokens)]
        subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        counts = {}
        # rocprof-sys flat-profile: functions-*.json {name: [slice ids...]}
        for p in sorted(Path(td).rglob("functions-*.json")):
            try:
                d = json.loads(p.read_text(errors="replace"))
                funcs = d.get("rocprofiler-systems", {}).get("functions", {})
                for name, ids in funcs.items():
                    counts[name] = len(ids) if isinstance(ids, list) else 1
            except Exception:
                pass
        if counts:
            return {"_tracer": "rocprof-sys-run", "_n_tokens_traced": n_tokens, **counts}
        # rocprofv3 style: CSV kernel trace
        for p in sorted(Path(td).rglob("*")):
            if not p.is_file() or p.stat().st_size == 0:
                continue
            head = p.read_text(errors="replace")[:4096]
            if "Kernel_Name" not in head and "kernel_name" not in head.lower():
                continue
            try:
                import csv as _csv
                rows = list(_csv.DictReader(p.open(errors="replace")))
                key = next((c for c in rows[0] if "ernel_name" in c), None) if rows else None
                if key:
                    for r in rows:
                        counts[r[key]] = counts.get(r[key], 0) + 1
            except Exception:
                continue
        if counts:
            return {"_tracer": "rocprofv3", "_n_tokens_traced": n_tokens, **counts}
        return {"_tracer": f"{Path(tracer).name} (trace produced no parsable kernel records)"}



def dep_list():
    """deps = pip freeze, fall back to uv pip list (uv venvs ship no pip)."""
    out = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                         capture_output=True, text=True).stdout.strip()
    if out:
        return out.splitlines()
    try:
        out = subprocess.run(["uv", "pip", "list", "--python", sys.executable,
                              "--format", "freeze"],
                             capture_output=True, text=True).stdout.strip()
        return out.splitlines()
    except OSError:
        return []


def write_manifest(out: Path, model_id, model_dir, model_md5, kernels_used=None):
    sha, dirty = git_state()
    manifest = {
        "run_utc_box": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_utc_note": "box clock (may lag NTP)",
        "repo_commit": sha,
        "repo_dirty": dirty,
        "argv": sys.argv,
        "model_id": model_id,
        "model_md5": model_md5,
        "loaded_libs_md5": loaded_libs(),
        "kernels_used": kernels_used if kernels_used is not None else {"_status": "not traced (run with --trace-kernels)"},
        "python": sys.version.split()[0],
        "deps": dep_list(),
        "env": runtime_info(),
    }
    (out / f"run-manifest-{model_id}.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---------------------------------------------------------------- report

def write_report(out: Path, results):
    lines = ["# gauntlet report", ""]
    for r in results.get("gate_lock", []):
        verdict = "PASS" if r["ok"] else "FAIL"
        lines.append(f"- GATE-LOCK (gate immovability): {verdict} - {r['status']}")
    for g in ("gate1", "gate2", "gate3"):
        for r in results.get(g, []):
            mid = r.get("model_id", "?")
            if g == "gate1":
                verdict = "PASS" if r["ok"] else "FAIL"
                lines.append(f"- GATE1 (validity) {mid} {r.get('length', '')}: {verdict}"
                             + (f" - {'; '.join(r['failures'])}" if r["failures"] else ""))
            elif g == "gate2":
                verdict = "PASS" if r["ok"] else "FAIL"
                extra = f" (vs baseline {r.get('vs_baseline', 'n/a')})" if "vs_baseline" in r else ""
                lines.append(f"- GATE2 (speed) {mid}: {verdict} - prefill {r['prefill_tok_s']} tok/s ({r.get('prefill_tokens', '?')} tok context), "
                             f"decode {r['decode_tok_s']} tok/s, {r['ms_per_step']} ms/step{extra}")
            else:
                verdict = "PASS" if r["ok"] else "FAIL"
                lines.append(f"- GATE3 (answers) {mid}: {verdict} - {r['score']}"
                             + ("" if r["ok"] else " - failed: " +
                                ", ".join(x["id"] for x in r["rows"] if not x["passed"])))
    for r in results.get("manifest", []):
        mid = r.get("model_id", "?")
        verdict = "PASS" if r["ok"] else "FAIL"
        lines.append(f"- GATE-M (manifest) {mid}: {verdict}"
                     + ("" if r["ok"] else f" - {r['status']} (NO MERGE)"))
    lines.append("")
    lines.append("## gate3 detail")
    for r in results.get("gate3", []):
        lines.append(f"### {r['model_id']}")
        for row in r["rows"]:
            mark = "ok " if row["passed"] else "FAIL"
            lines.append(f"- [{mark}] {row['id']} expected `{row['expected']}` got: {row['got']!r}")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="HF slug or local dir")
    ap.add_argument("--model-id", help="stable id (defaults to gauntlet entry / slug)")
    ap.add_argument("--gauntlet", action="store_true", help="run all gauntlet models")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set-pin", action="store_true", help="store this run's token stream as the pin")
    ap.add_argument("--trace-kernels", action="store_true",
                    help="record the dispatched kernel inventory in the manifest (extra short traced run; speed gate stays untraced)")
    args = ap.parse_args()

    g = json.loads((HERE / "gauntlet.json").read_text())
    models = g["models"] if args.gauntlet else [
        {"id": args.model_id or args.model.rsplit("/", 1)[-1], "mlx": args.model, "chat": True}]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"gate1": [], "gate2": [], "gate3": [], "manifest": [], "gate_lock": [gate_lock_check()]}

    for entry in models:
        model_id = entry["id"]
        model, tokenizer, model_dir = load_engine(entry["mlx"])
        model_md5 = model_dir_md5(model_dir)
        kernels = run_kernel_trace(model_dir) if args.trace_kernels else None
        manifest = write_manifest(out, model_id, model_dir, model_md5, kernels)
        if args.trace_kernels:
            env = manifest["env"]
            env_ok = bool(env.get("rocm_version")) and bool(env.get("gpu_targets"))
            inv_ok = isinstance(kernels, dict) and str(kernels.get("_tracer", "")).startswith("rocprof") and any(
                k for k in kernels if not k.startswith("_"))
            m_ok = inv_ok and env_ok
            status = "ok" if m_ok else "; ".join(
                ["missing or unparsable kernel inventory" if not inv_ok else "",
                 "driver block incomplete" if not env_ok else ""]).strip("; ") or "incomplete"
            results["manifest"].append({"model_id": model_id, "ok": m_ok, "status": status})
        results["gate1"].extend(gate1(model, tokenizer, model_id, g.get("identity_gen_tokens", g["gen_tokens"]),
                                     args.set_pin, chat=entry["chat"], lengths=g.get("identity_lengths", {"idfull": None})))
        prefill_ids = encode(tokenizer, (BATTERY / "identity_prompt.txt").read_text(), chat=entry["chat"])
        results["gate2"].append(gate2(model, tokenizer, model_id, prefill_ids, g["gen_tokens"], g["speed_measures"]))
        r3 = gate3(model, tokenizer, entry)
        r3["model_id"] = model_id
        results["gate3"].append(r3)
        del model
        try:
            import mlx.core as mx
            mx.metal.clear_cache()
        except Exception:
            pass

    write_report(out, results)
    print(f"report: {out / 'report.md'}")
    all_ok = all(r["ok"] for r in results["gate1"] + results["gate2"] + results["gate3"]
                 + results.get("manifest", []) + results.get("gate_lock", []))
    print("GATE1/GATE2/GATE3:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
