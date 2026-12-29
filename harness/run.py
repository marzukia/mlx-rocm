#!/usr/bin/env python3
# ruff: noqa: B023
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
import glob
import hashlib
import json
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
PARITY_PATCHES = {}  # per-model provenance for the run manifest (cloudy ruling 12-09)

SCENARIO_MAX_TOKENS = 1024  # qwen3 thinking phase needs headroom (uniform for all models); greedy = deterministic


GATE_FILES = [
    "harness/run.py",
    "harness/kernel_trace.py",
    "harness/llama_arm.py",
    "harness/gauntlet.json",
    "harness/f32_logits.py",
    "harness/rope_freqs_patch.py",
    "harness/battery/identity_prompt.txt",
    "harness/battery/needle_a.txt",
    "harness/battery/needle_b.txt",
    "harness/battery/scenarios.json",
    "scripts/pr_evidence.sh",
    "scripts/build.sh",
    "GATE-CHANGELOG.md",
    "DESIGN.md",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate_lock_check():
    """The gate is immovable: every run re-hashes the gate definition and
    fails the run if anything moved without a re-lock. Moving the goal posts
    is a detected condition, not a trust assumption.
    (F1/F2/F8: canonical target set, tap binding, pin coverage, no no-op PASS.)"""
    lock_path = HERE / "gate_lock.json"
    if not lock_path.exists():
        return {"ok": True, "binding": False, "status": "no lock (pre-lock era)"}
    lock = json.loads(lock_path.read_text())
    state = lock.get("state", "pending_op_tap")
    if state != "active":
        return {
            "ok": True,
            "binding": False,
            "status": f"NOT CHECKED (lock {state}) - activates on op tap",
        }
    # tap binding: the lock file must be byte-identical to the tap commit's copy
    tap = lock.get("tap_commit", "")
    if not tap:
        return {"ok": False, "binding": True, "status": "active lock has no tap_commit"}
    try:
        tap_bytes = subprocess.run(
            ["git", "show", f"{tap}:harness/gate_lock.json"],
            cwd=ROOT,
            capture_output=True,
            check=False,
        ).stdout
        if tap_bytes != lock_path.read_bytes():
            return {"ok": False, "binding": True, "status": "lock edited since tap"}
    except Exception:  # noqa: BLE001
        return {
            "ok": False,
            "binding": True,
            "status": f"tap commit {tap[:8]} unreadable",
        }
    # canonical target set: every gate file must be a lock target
    missing = [f for f in GATE_FILES if f not in lock.get("files", {})]
    if missing or not lock.get("files"):
        return {
            "ok": False,
            "binding": True,
            "status": f"lock target set incomplete: {', '.join(missing) or 'empty'}",
        }
    mismatches = []
    for f, h in lock.get("files", {}).items():
        p = ROOT / f
        if not p.exists() or sha256_file(p) != h:
            mismatches.append(f)
    if mismatches:
        return {
            "ok": False,
            "binding": True,
            "status": f"goalposts moved without re-lock: {', '.join(mismatches)}",
        }
    # pins are gate reference values: covered, set-and-hash, no drift
    pin_dir = HERE / "pins"
    pinned = lock.get("pins", {})
    on_disk = {}
    if pin_dir.exists():
        for p in sorted(pin_dir.glob("*.json")):
            on_disk[p.name] = sha256_file(p)
    if set(on_disk) != set(pinned):
        return {
            "ok": False,
            "binding": True,
            "status": f"pin set changed without re-lock (disk={sorted(on_disk)} lock={sorted(pinned)})",
        }
    for name, h in pinned.items():
        if on_disk.get(name) != h:
            return {
                "ok": False,
                "binding": True,
                "status": f"pin {name} edited without re-lock",
            }
    return {
        "ok": True,
        "binding": True,
        "status": f"locked v{lock.get('version')} - gate + pins hash-match tap {tap[:8]}",
    }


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
    import mlx_lm
    from huggingface_hub import snapshot_download

    model_dir = Path(model_src)
    if not model_dir.is_dir():
        model_dir = Path(snapshot_download(model_src))
    model, tokenizer = mlx_lm.utils.load(str(model_dir))
    if os.environ.get("MLX_ROCM_F32_LOGITS", "1") != "0":
        import f32_logits

        f32_logits.wrap_f32_logits(model)
    import rope_freqs_patch

    if os.environ.get("MLX_ROCM_ROPE_FREQS", "1") != "0":
        PARITY_PATCHES["rope_freq_select"] = rope_freqs_patch.wrap_rope_freq_select(
            model, str(model_dir)
        )
    else:
        PARITY_PATCHES["rope_freq_select"] = {
            "version": rope_freqs_patch.PATCH_VERSION,
            "applied": 0,
            "status": "kill-switch off",
        }
    return model, tokenizer, model_dir


def encode(tokenizer, text, chat: bool):
    if chat:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=False,
        )
    return tokenizer.encode([text])[0]


# ---------------------------------------------------------------- gate 1


def finite_probe(model, tokenizer, n_tokens=64):
    import mlx.core as mx

    ids = encode(
        tokenizer, "The quick brown fox jumps over the lazy dog. " * 3, chat=False
    )
    ids = ids[:n_tokens]
    logits = model(mx.array([ids]))
    mx.eval(logits)
    ok = bool(mx.all(mx.isfinite(logits)).item())
    del logits
    return ok


DEGENERACY_MIN_DIVERSITY = (
    0.2  # <20% unique tokens over the long window = collapse (tunable)
)


def token_stream_sanity(ids, gen_tokens):
    """No single-token loop (localized), no low-diversity collapse. Early stop:
    a diverse stream ending before the requested length is an EOS-class completion
    (noted, not a failure); a short low-diversity stream is degenerate (failure)."""
    n = len(ids)
    if n < 16:
        return [f"short output ({n} tokens, expected ~{gen_tokens})"], []
    problems, notes = [], []
    for i in range(n - 7):
        if (
            ids[i]
            == ids[i + 1]
            == ids[i + 2]
            == ids[i + 3]
            == ids[i + 4]
            == ids[i + 5]
            == ids[i + 6]
            == ids[i + 7]
        ):
            problems.append(f"single-token loop at position {i} (id {ids[i]})")
            break
    unique = len(set(ids))
    diversity = unique / n
    if diversity < DEGENERACY_MIN_DIVERSITY:
        problems.append(
            f"degenerate low-diversity output: {unique} unique / {n} tokens (diversity {diversity:.3f})"
        )
    elif n < gen_tokens:
        notes.append(f"completed early at {n}/{gen_tokens} (diverse, EOS-class)")
    return problems, notes


def identity_run(model, tokenizer, ids_prompt, gen_tokens):
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    out = mx.array(list(ids_prompt), dtype=mx.int32)
    return [int(tok) for tok, _ in generate_step(out, model, max_tokens=gen_tokens)]


def chat_closed_ids(tokenizer, text, target_len):
    """Closed-chat prompt of exactly target_len tokens: template open + K content
    + template close (the instruct form the model was trained on). Returns
    (ids, seg_text) where seg_text is the content-only segment - the llama parity
    arm feeds seg_text and lets the GGUF's embedded template close it, so both
    arms build the same vector from the same K selection.

    The pre-v1.5 vector was full_ids[:128] - a mid-content cut with NO closing
    tokens (a dangling user message). That vector, not the engine, was the phi4
    id128 red: the closed form is clean on the same weights (op order 12-09,
    template parity; phi4 div 0.123 open-cut vs 0.371 closed, llama arm 0.451
    on its closed prompt, 12-09 parity probe)."""
    probe = "a"
    p_ids = tokenizer.encode([probe])[0]
    r1 = tokenizer.encode(
        [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": probe}],
                add_generation_prompt=True,
                tokenize=False,
            )
        ]
    )[0]
    O = len(r1) - len(
        p_ids
    )  # template overhead estimate (probe render); whitespace-sensitive
    # tokenizers (SentencePiece class) can shift it +- a few tokens, so the final K is found by
    # direct search over a small window, first exact hit wins (deterministic).
    content_ids = tokenizer.encode([text])[0]
    ids, seg = None, None
    lo = max(1, target_len - O - 4)
    hi = min(len(content_ids), target_len - O + 4)
    for k in range(lo, hi + 1):
        seg_text = tokenizer.decode(list(content_ids[:k]))
        cand = tokenizer.encode(
            [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": seg_text}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
            ]
        )[0]
        if len(cand) == target_len:
            ids, seg = cand, seg_text
            break
    if ids is None:
        raise ValueError(
            f"closed {target_len}-token vector not derivable (O={O}, content {len(content_ids)} tok)"
        )
    return list(ids), seg


def pin_provenance():
    """Build provenance recorded into the pin at set time (v1.12 prevention).
    The pin is only as trustworthy as the build that produced it: the
    04:34:50 pin-vintage defect (staged without provenance, never reproduced
    by any subsequent build - the deterministic signature, leg 4) is
    diagnosed from these fields, not assumed."""
    sha, dirty = git_state()
    wheel = "unknown"
    try:
        import site

        for sp in site.getsitepackages():
            for d in sorted(Path(sp).glob("mlx-*.dist-info")):
                wheel = d.name[: -len(".dist-info")]
    except Exception:  # noqa: BLE001, S110
        pass
    rocm = "unknown"
    for f in ("/opt/rocm/rocm_version.txt", "/opt/rocm/.info/version"):
        p = Path(f)
        if p.exists():
            rocm = p.read_text().strip()
            break
    return {
        "set_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo_commit": sha,
        "repo_dirty": dirty,
        "mlx_wheel": wheel,
        "venv": sys.executable,
        "rocm_version": rocm,
    }


def gate1(
    model, tokenizer, model_id, gen_tokens, set_pin=False, chat=False, lengths=None
):
    """Length ladder (op order: 128 + full-length degeneracy tests). Each length
    gets its own stream pin; every length binds. A length-dependent regression
    that the single full-length run cannot see is caught by the ladder."""
    text = (BATTERY / "identity_prompt.txt").read_text()
    full_ids = encode(tokenizer, text, chat=chat)
    prompt_sha = hashlib.sha256(text.encode()).hexdigest()
    probe_failed = not finite_probe(model, tokenizer)
    results = []
    for idx, (name, length) in enumerate(lengths.items()):
        if length is None:
            ids_prompt, prompt_form = full_ids, "full"
        elif chat:
            ids_prompt, _seg = chat_closed_ids(tokenizer, text, length)
            prompt_form = "closed-chat"
        else:
            ids_prompt, prompt_form = full_ids[:length], "open-cut"
        stream = identity_run(model, tokenizer, ids_prompt, gen_tokens)
        failures = []
        notes = []
        if probe_failed and idx == 0:
            failures.append("non-finite logits in probe forward")
        san, notes = token_stream_sanity(stream, gen_tokens)
        failures += san
        pin_path = PINS / f"{model_id}.{name}.json"
        identity = None
        if set_pin:
            PINS.mkdir(exist_ok=True)
            pin_path.write_text(
                json.dumps(
                    {
                        "model_id": model_id,
                        "length": name,
                        "prompt_tokens": len(ids_prompt),
                        "gen_tokens": gen_tokens,
                        "prompt_sha": prompt_sha,
                        "prompt_form": prompt_form,
                        "op_approval": os.environ.get("OP_APPROVAL", ""),
                        "provenance": pin_provenance(),
                        "tokens": stream,
                    },
                    indent=0,
                )
            )
            identity = "pin set"
        elif pin_path.exists():
            pin = json.loads(pin_path.read_text())
            if pin["prompt_sha"] != prompt_sha:
                failures.append("identity prompt changed since pin (battery drift)")
            if pin.get("prompt_tokens") != len(ids_prompt):
                failures.append("identity length changed since pin (gate drift)")
            if pin.get("prompt_form") != prompt_form:
                failures.append(
                    f"pin prompt form {pin.get('prompt_form') or 'open-cut (pre-v1.5)'} != {prompt_form} (gate drift - re-stage owed)"
                )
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
        results.append(
            {
                "model_id": model_id,
                "length": name,
                "prefill_tokens": len(ids_prompt),
                "identity": identity,
                "failures": failures,
                "notes": notes,
                "ok": not failures,
            }
        )
    return results


# ---------------------------------------------------------------- gate 2


def clock_sample(duration_s=1.0, interval_ms=200):
    """F3: measured clock/thermal state, recorded in baseline + manifest.
    Returns what is readable; 'unreadable' is a recorded state, not a silence."""
    import glob

    freq_paths = sorted(glob.glob("/sys/class/hwmon/hwmon*/freq*_input"))
    dpm_paths = sorted(glob.glob("/sys/class/drm/card*/device/pp_dpm_sclk"))
    samples = []
    end = time.time() + duration_s
    while time.time() < end:
        vals = []
        for p in freq_paths[:4]:
            try:
                vals.append(int(Path(p).read_text().strip()))
            except Exception:  # noqa: BLE001, S110
                pass
        for p in dpm_paths[:2]:
            try:
                vals.append(Path(p).read_text().strip())
            except Exception:  # noqa: BLE001, S110
                pass
        samples.append(vals)
        time.sleep(interval_ms / 1000.0)
    nums = [v for s in samples for v in s if isinstance(v, int)]
    strs = [v for s in samples for v in s if isinstance(v, str)]
    if nums:
        return {"sclk_mhz_min": min(nums), "sclk_mhz_max": max(nums)}
    if strs:
        return {"dpm_state": sorted(set(strs))}
    return {"note": "unreadable (no clock sysfs visible to this user)"}


def gate2(model, tokenizer, model_id, prefill_ids, gen_tokens, n_measures):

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
        "clock": clock_sample(),
        "ok": decode_wall > 0,
    }
    # F3: the baseline is a gate reference value - validated, bounded both ways, prefill included.
    baseline = PINS / f"{model_id}.speed.json"
    lock_active = gate_lock_check().get("binding", False)
    result["baseline_state"] = "unbound"
    if baseline.exists():
        try:
            b = json.loads(baseline.read_text())
            assert b["decode_tok_s"] > 0 and b["prefill_tok_s"] > 0 and b.get("commit")
            d = result["decode_tok_s"] / b["decode_tok_s"]
            p = result["prefill_tok_s"] / b["prefill_tok_s"]
            result["baseline_decode_tok_s"] = b["decode_tok_s"]
            result["vs_baseline"] = (
                f"decode {(d - 1) * 100:+.1f}%, prefill {(p - 1) * 100:+.1f}%"
            )
            result["baseline_state"] = "bound"
            result["ok"] = result["ok"] and 0.95 <= d <= 1.05 and 0.95 <= p <= 1.05
        except (ValueError, KeyError, TypeError, AssertionError, json.JSONDecodeError):
            result["baseline_state"] = "invalid"
            result["ok"] = False
    elif lock_active:
        result["baseline_state"] = "unbound (post-activation)"
        result["ok"] = False
    return result


def mtp_gate(model, tokenizer, model_id, entry, model_dir, n_measures):
    """The MTP speed legs (op order 12-14): per k in entry["mtp"], the MTP
    decode (the shared MTPDraft module, the 12-14 norm fix: the 1-centered
    checkpoint norms load as 1.0 + w) on the identity prompt, the battery
    protocol (the prefill + 256 decode wall split, median of n_measures,
    warmup first). Reference data - reported, not gated (the 12-09 audit
    stance: the gauntlet is an audit, not a target). The banked llama MTP
    anchor is the % denominator (the GATE-PARITY-MTP pattern)."""
    from mtp_draft import MTPDraft, load_mtp_weights, make_lm_head, mtp_generate

    mtp_w = load_mtp_weights(model_dir)
    if mtp_w is None:
        return {
            "model_id": model_id,
            "status": "weights sidecar missing (mtp_weights.pkl)",
            "legs": [],
        }
    lm = model.language_model
    lmh, embed = make_lm_head(lm)
    mtp = MTPDraft(mtp_w, lm.args)
    mtp.bind(embed, lmh)
    ids = encode(
        tokenizer, (BATTERY / "identity_prompt.txt").read_text(), chat=entry["chat"]
    )
    legs = []
    for k in entry["mtp"]:
        mtp_generate(lm, mtp, ids, 8, k, lmh)  # warmup, unmeasured
        pre = statistics.median(
            [mtp_generate(lm, mtp, ids, 1, k, lmh) for _ in range(n_measures)]
        )
        full = statistics.median(
            [mtp_generate(lm, mtp, ids, 256, k, lmh) for _ in range(n_measures)]
        )
        dw = full - pre
        legs.append(
            {
                "k": k,
                "decode_tok_s": round(255.0 / dw, 2),
                "ms_per_step": round(1000.0 * dw / 255.0, 2),
            }
        )
    return {"model_id": model_id, "status": "ok", "legs": legs}


# ---------------------------------------------------------------- gate 3


def answer_segment(text, thinking_cfg):
    """s09 correct reasoning parser (op 12-07) - PRE-REGISTERED in
    GATE-CHANGELOG v1.1 before the first graded run. Grades the ANSWER
    segment of a thinking model's output, not the raw stream:
      thinking=none -> identity (full text is the answer segment)
      thinking=free -> free-text thinking model: span/raw-delimiter
          forms strip the block and grade the FIRST non-empty line of
          the remainder (v1.1.1/v1.1.2); plain free-text with no
          delimiter (qwen3.5 "Thinking Process:" class) grades the
          LAST non-empty line (v1.1.3, cloudy ruling 12-08 - thinking
          occupies the preceding lines)
      thinking=tag:<name> -> strip through the LAST </name>; the
          remainder is the answer
    exact-kind scenarios grade this segment; contains-kind keep
    full-text matching. MUST stay byte-identical to the copy in the
    other arm script (run.py <-> llama_arm.py grade identically)."""
    if thinking_cfg in (None, "", "none"):
        return text
    if thinking_cfg == "free":
        # v1.1.2 (pre-registered, 12-08): the span path below is byte-for-byte
        # v1.1.1 (reproduces the MLX 10/10); the elif adds the llama.cpp
        # raw [Start thinking]/[End thinking] form.
        # strip a leading span-tagged thinking block (chat-templated
        # prompts make the model open the span before the answer -
        # verified qwen3-4b s09, 12-07); the answer is the first
        # non-empty line of what remains (verified on 1024-token
        # s01 + s09 outputs, raw and chat-templated).
        stripped = False
        if text.lstrip().startswith("<think>"):
            close = text.find("</think>")
            text = text[close + 9 :] if close >= 0 else text
            stripped = True
        elif text.lstrip().startswith("[Start thinking]"):  # v1.1.2: llama.cpp raw form
            close = text.find("[End thinking]")
            text = text[close + 15 :] if close >= 0 else text
            stripped = True
        lines = [l for l in text.splitlines() if l.strip()]
        # v1.1.3 (cloudy ruling 12-08): stripped delimiter forms keep the
        # first-line rule (span/raw - byte-for-byte v1.1.2); plain free-text
        # (no delimiter - qwen3.5 "Thinking Process:" class) = the LAST
        # non-empty line is the answer (thinking occupies preceding lines).
        return lines[0] if (stripped and lines) else (lines[-1] if lines else text)

    if thinking_cfg.startswith("tag:"):
        name = thinking_cfg[4:]
        close = "</" + name + ">"
        idx = text.rfind(close)
        return text[idx + len(close) :] if idx >= 0 else text
    return text


def vision_path(model, model_dir):
    """Image-gate capability probe (records a gap, not a FAIL): the loaded
    model must retain the vision tower and expose the processor +
    embed_inputs. The current mlx build sanitizes the vision tower out
    (gemma4.py / qwen3_5.py skip the vision_tower / model.visual keys), so
    mm models load text-only until the engine lands the vision path
    (pre-registered engine gap, GATE-CHANGELOG v1.2)."""
    if not hasattr(model, "embed_inputs"):
        return None
    try:
        from mlx_lm.processors import load_processor
        from mlx_lm.utils import load_config
    except ImportError:
        return None
    cfg = load_config(model_dir)
    if not cfg.get("vision_config"):
        return None
    return load_processor(model, cfg)  # None when the processor type is not registered


def gate3(model, tokenizer, gauntlet_entry, scenario_max, model_dir=None):
    import mlx.core as mx
    import mlx_lm

    scenarios = json.loads((BATTERY / "scenarios.json").read_text())
    needle = {
        "@NEEDLE_A@": (BATTERY / "needle_a.txt").read_text().strip(),
        "@NEEDLE_B@": (BATTERY / "needle_b.txt").read_text().strip(),
    }
    mm = bool(gauntlet_entry.get("mm"))
    proc = vision_path(model, model_dir) if (mm and model_dir) else None
    rows = []
    for s in scenarios:
        prompt = s["prompt"]
        for k, v in needle.items():
            prompt = prompt.replace(k, v)
        if s.get("image"):
            if not mm:
                rows.append(
                    {
                        "id": s["id"],
                        "passed": None,
                        "expected": s["expected"],
                        "skipped": "image gate: model not in mm scope (op order 12-08: the two multimodal models only)",
                        "got": "",
                    }
                )
                continue
            if proc is None:
                rows.append(
                    {
                        "id": s["id"],
                        "passed": None,
                        "expected": s["expected"],
                        "skipped": "no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)",
                        "got": "",
                    }
                )
                continue
            import numpy as np
            from PIL import Image

            img = np.asarray(Image.open(BATTERY / "images" / s["image"]).convert("RGB"))
            ptext = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
            p2, pixel_values = proc(ptext, images=[img])
            ids2 = tokenizer.encode(p2, add_special_tokens=False)
            emb = model.embed_inputs(
                mx.array(ids2), pixel_values=mx.array(pixel_values)
            )
            mx.eval(emb)
            out = mlx_lm.generate(
                model,
                tokenizer,
                prompt=ids2,
                max_tokens=scenario_max,
                input_embeddings=emb,
            )
            raw = out.strip()
            text = " ".join(raw.split())
            want = s["expected"].strip().lower()
            if s["kind"] == "exact":
                passed = (
                    answer_segment(raw, gauntlet_entry.get("thinking", "none"))
                    .strip()
                    .lower()
                    == want
                )
            else:
                passed = want in text.lower()
            rows.append(
                {
                    "id": s["id"],
                    "passed": passed,
                    "expected": s["expected"],
                    "got": text[:200],
                }
            )
            continue
        ids = encode(tokenizer, prompt, chat=gauntlet_entry["chat"])
        out = mlx_lm.generate(model, tokenizer, prompt=ids, max_tokens=scenario_max)
        raw = out.strip()
        specials = getattr(tokenizer, "all_special_tokens", None) or [
            "<end_of_turn>",
            "<start_of_turn>",
            "</s>",
            "<end>",
        ]

        def clean(t):
            for sp in specials:
                t = t.replace(sp, " ")
            return " ".join(t.split())

        text = clean(raw)
        want = s["expected"].strip().lower()
        if s["kind"] == "exact":
            passed = (
                clean(
                    answer_segment(raw, gauntlet_entry.get("thinking", "none"))
                ).lower()
                == want
            )
        else:
            passed = want in text.lower()
        rows.append(
            {
                "id": s["id"],
                "passed": passed,
                "expected": s["expected"],
                "got": text[:200],
            }
        )
    judged = [r for r in rows if r["passed"] is not None]
    ok = len(judged) > 0 and all(r["passed"] for r in judged)
    score = f"{sum(1 for r in judged if r['passed'])}/{len(judged)}"
    if len(rows) > len(judged):
        score += f" (skipped {len(rows) - len(judged)})"
    return {"model_id": "", "ok": ok, "score": score, "rows": rows}


# ---------------------------------------------------------------- manifest


def git_state():
    def run(*a):
        return subprocess.run(
            a, cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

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
            return subprocess.run(
                cmd, capture_output=True, text=True, timeout=to, check=False
            ).stdout.strip()
        except Exception:  # noqa: BLE001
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
    drv = try_run(
        ["sh", "-c", "modinfo amdgpu 2>/dev/null | awk '/^version/{print $3; exit}'"]
    )
    if drv:
        info["amdgpu_driver_version"] = drv
    else:
        info["amdgpu_driver_version"] = "unknown"
    fw = try_run(["sh", "-c", "ls /sys/kernel/firmware/amdgpu 2>/dev/null"])
    info["amdgpu_firmware_files"] = fw.splitlines() if fw else []
    try:
        info["gpu_targets"] = try_run(["rocm_agent_enumerator"]).splitlines()
    except Exception:  # noqa: BLE001
        info["gpu_targets"] = []
    info["clock_policy"] = "as-ran (unlocked)"
    # compiler flags: the build CMAKE_ARGS (the wheel's compiler config) as a
    # named field (the profile-mismatch prevention, 12-17 gate change). build.sh
    # writes .build-flags.txt at build time; the fallback is the queryable
    # compiler state (hipcc version) if the file is absent. A profile-mismatch
    # (the GEMM path differs between runs) is diagnosed from these, not assumed.
    bf = Path(ROOT) / ".build-flags.txt"
    if bf.exists():
        info["compiler_flags"] = bf.read_text().strip()
    else:
        hv = try_run(["hipcc", "--version"])
        info["compiler_flags"] = "queryable-only (build-flags absent): " + (
            hv.splitlines()[0] if hv else "hipcc version unknown"
        )
    # profiler state: the ROCPROF_TRACER env + the resolved tracer (the
    # profiler config is a named field, not assumed).
    info["profiler_state"] = {
        "ROCPROF_TRACER": os.environ.get("ROCPROF_TRACER", "unset"),
        "tracer": _find_tracer() or "none",
    }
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
            cmd = [
                tracer,
                "--flat-profile",
                "--device",
                "--output",
                td,
                "--",
                sys.executable,
                str(HERE / "kernel_trace.py"),
                str(model_dir),
                str(n_tokens),
            ]
        else:
            cmd = [
                tracer,
                "--kernel-trace",
                "-o",
                td,
                sys.executable,
                str(HERE / "kernel_trace.py"),
                str(model_dir),
                str(n_tokens),
            ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        counts = {}
        # rocprof-sys flat-profile: functions-*.json {name: [slice ids...]}
        for p in sorted(Path(td).rglob("functions-*.json")):
            try:
                d = json.loads(p.read_text(errors="replace"))
                funcs = d.get("rocprofiler-systems", {}).get("functions", {})
                for name, ids in funcs.items():
                    counts[name] = len(ids) if isinstance(ids, list) else 1
            except Exception:  # noqa: BLE001, S110
                pass
        if counts:
            return {
                "_tracer": "rocprof-sys-run",
                "_n_tokens_traced": n_tokens,
                **counts,
            }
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
                key = (
                    next((c for c in rows[0] if "ernel_name" in c), None)
                    if rows
                    else None
                )
                if key:
                    for r in rows:
                        counts[r[key]] = counts.get(r[key], 0) + 1
            except Exception:  # noqa: BLE001, S112
                continue
        if counts:
            return {"_tracer": "rocprofv3", "_n_tokens_traced": n_tokens, **counts}
        return {
            "_tracer": f"{Path(tracer).name} (trace produced no parsable kernel records)"
        }


def dep_list():
    """deps = pip freeze, fall back to uv pip list (uv venvs ship no pip)."""
    out = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if out:
        return out.splitlines()
    try:
        out = subprocess.run(
            ["uv", "pip", "list", "--python", sys.executable, "--format", "freeze"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return out.splitlines()
    except OSError:
        return []


def write_manifest(
    out: Path, model_id, model_dir, model_md5, kernels_used=None, model_revision=None
):
    sha, dirty = git_state()
    manifest = {
        "run_utc_box": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_utc_note": "box clock (may lag NTP)",
        "repo_commit": sha,
        "repo_dirty": dirty,
        "argv": sys.argv,
        "model_id": model_id,
        "model_md5": model_md5,
        "model_revision": model_revision,
        "parity_patches": {k: dict(v) for k, v in PARITY_PATCHES.items()},
        "loaded_libs_md5": loaded_libs(),
        "kernels_used": (
            kernels_used
            if kernels_used is not None
            else {"_status": "not traced (run with --trace-kernels)"}
        ),
        "python": sys.version.split()[0],
        "deps": dep_list(),
        "env": runtime_info(),
    }
    (out / f"run-manifest-{model_id}.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---------------------------------------------------------------- report


def parity_reference():
    """Banked llama.cpp SAME-GPU anchor (op order 12-09, permanent gate change):
    every gauntlet report carries the parity deficit per model - llama prefill |
    llama decode | ours prefill | ours decode | deficit (ratio + the number to
    close). Reference = the banked 12-09 table (f10ff3b, RX 9070 XT -ngl 99, temp
    0, prompt_sha d28eebde); re-measure ONLY when the build or the device changes
    (a new provenance line), never per run. CPU-arm numbers are off the record
    (VOID-REJECTED) and never enter these columns. Returns {model_id: row} +
    _device provenance line, or None if the bank is missing (reported, not
    skipped)."""
    p = HERE / "pins" / "llama-anchors-9070xt-1209.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    g = json.loads((HERE / "gauntlet.json").read_text())
    by_name = {m["name"]: m["id"] for m in g["models"]}
    out = {}
    for row in d.get("rows", []):
        if "error" in row:
            continue
        mid = by_name.get(row.get("model"))
        if mid:
            out[mid] = {
                "lpref": row["prefill_tok_s"],
                "ldecode": row["decode_tok_s"],
                "gguf": row.get("gguf_file"),
                "md5": row.get("gguf_md5"),
            }
    if not out:
        return None
    out["_device"] = (
        f"llama.cpp {d.get('build', '?')}, device {d.get('class', '?')}, "
        f"temp 0, prompt_sha {d.get('prompt_sha', '?')[:12]}"
    )
    return out


def mtp_parity_reference():
    """Banked llama.cpp MTP (draft-mtp) SAME-GPU reference (op order 12-14,
    the like-for-like GPU run): every gauntlet report carries the MTP parity
    line per MTP-capable model - our decode (no MTP) vs the llama AR decode +
    vs the llama MTP k=max (the chase target: the ratio + the tok/s to close),
    plus the llama MTP draft acceptance per k. Reference = the banked 12-14
    table (f10ff3b build-rocm HIP, RX 9070 XT -ngl 99, -t 8, temp 0,
    prompt_sha d28eebde); re-measure ONLY when the build or the device
    changes (a new provenance line lands with the new bank) - never per run.
    CPU-build numbers are VOID (the 12-14 CPU incident, off the record) and
    never enter these columns. Returns {model_id: {ar, ks, gguf, md5}} +
    _device provenance, or None if the bank is missing or empty (reported,
    not skipped)."""
    p = HERE / "pins" / "llama-mtp-anchors-9070xt-1214.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    g = json.loads((HERE / "gauntlet.json").read_text())
    by_name = {m["name"]: m["id"] for m in g["models"]}
    out = {}
    for row in d.get("rows", []):
        if "error" in row:
            continue
        mid = by_name.get(row.get("model"))
        if not mid:
            continue
        e = out.setdefault(
            mid, {"ks": {}, "gguf": row.get("gguf_file"), "md5": row.get("gguf_md5")}
        )
        if row.get("spec") == "none":
            e["ar"] = row
        else:
            e["ks"][int(row.get("draft_n_max", 0))] = row
    for mid in [m for m, e in out.items() if "ar" not in e or not e["ks"]]:
        del out[mid]
    if not out:
        return None
    out["_device"] = (
        f"llama.cpp {d.get('build', '?')}, device {d.get('class', '?')}, "
        f"temp 0, prompt_sha {d.get('prompt_sha', '?')[:12]}"
    )
    return out


def write_report(out: Path, results):
    parity = parity_reference()
    mtp_parity = mtp_parity_reference()
    lines = ["# gauntlet report", ""]
    if parity:
        lines.append(
            f"- GATE-PARITY REF: {parity['_device']} (banked: harness/pins/llama-anchors-9070xt-1209.json)"
        )
    else:
        lines.append(
            "- GATE-PARITY REF: MISSING - banked llama anchor absent (harness/pins/llama-anchors-9070xt-1209.json) - parity deficit not reported"
        )
    if mtp_parity:
        lines.append(
            f"- GATE-PARITY-MTP REF: {mtp_parity['_device']} (banked: harness/pins/llama-mtp-anchors-9070xt-1214.json)"
        )
    else:
        lines.append(
            "- GATE-PARITY-MTP REF: MISSING - banked llama MTP anchor absent (harness/pins/llama-mtp-anchors-9070xt-1214.json) - MTP parity not reported"
        )
    for r in results.get("gate_lock", []):
        if r.get("binding"):
            verdict = "PASS" if r["ok"] else "FAIL"
            lines.append(f"- GATE-LOCK (gate immovability): {verdict} - {r['status']}")
        else:
            lines.append(
                f"- GATE-LOCK (gate immovability): NOT CHECKED - {r['status']}"
            )
    for g in ("gate1", "gate2", "gate3"):
        for r in results.get(g, []):
            mid = r.get("model_id", "?")
            if g == "gate1":
                verdict = "PASS" if r["ok"] else "FAIL"
                pin_state = r.get("identity", "")
                pin_marker = "UNSET" if pin_state.startswith("no pin") else pin_state
                lines.append(
                    f"- GATE1 (validity) {mid} {r.get('length', '')}: {verdict} [pin: {pin_marker}]"
                    + (f" - {'; '.join(r['failures'])}" if r["failures"] else "")
                    + (f" - notes: {'; '.join(r['notes'])}" if r.get("notes") else "")
                )
            elif g == "gate2":
                verdict = "PASS" if r["ok"] else "FAIL"
                extra = (
                    f" (vs baseline {r.get('vs_baseline', 'n/a')})"
                    if "vs_baseline" in r
                    else ""
                )
                lines.append(
                    f"- GATE2 (speed) {mid}: {verdict} [baseline: {r.get('baseline_state', 'unbound')}] - prefill {r['prefill_tok_s']} tok/s ({r.get('prefill_tokens', '?')} tok context), "
                    f"decode {r['decode_tok_s']} tok/s, {r['ms_per_step']} ms/step{extra}"
                )
                p = parity.get(mid) if parity else None
                if p:
                    rd = r["decode_tok_s"] / p["ldecode"] if p["ldecode"] else 0.0
                    rp = r["prefill_tok_s"] / p["lpref"] if p["lpref"] else 0.0
                    lines.append(
                        f"- GATE-PARITY {mid}: decode {r['decode_tok_s']} vs llama {p['ldecode']} "
                        f"({rd:.0%}; close {p['ldecode'] - r['decode_tok_s']:.1f} tok/s) | "
                        f"prefill {r['prefill_tok_s']} vs llama {p['lpref']} "
                        f"({rp:.0%}; close {p['lpref'] - r['prefill_tok_s']:.1f} tok/s) "
                        f"[ref gguf {p['gguf']} md5 {p['md5'][:8]}]"
                    )
                mp = mtp_parity.get(mid) if mtp_parity else None
                if mp:
                    ar = mp["ar"]["decode_tok_s"]
                    kmax = max(mp["ks"].keys())
                    mrow = mp["ks"][kmax]
                    md = r["decode_tok_s"]
                    pa = md / ar if ar else 0.0
                    pm = md / mrow["decode_tok_s"] if mrow["decode_tok_s"] else 0.0
                    accs = " ".join(
                        f"k={k} {mp['ks'][k]['draft_acceptance']:.2f}"
                        for k in sorted(mp["ks"])
                    )
                    lines.append(
                        f"- GATE-PARITY-MTP {mid}: decode {md} vs llama AR {ar} "
                        f"({pa:.0%}) | vs llama MTP k={kmax} {mrow['decode_tok_s']} "
                        f"({pm:.0%}; close {mrow['decode_tok_s'] - md:.1f} tok/s) "
                        f"[llama MTP acc {accs}] [ref gguf {mp['gguf']} md5 {mp['md5'][:8]}]"
                    )
                    mleg = next(
                        (m for m in results.get("mtp", []) if m.get("model_id") == mid),
                        None,
                    )
                    if mleg:
                        if mleg["status"] == "ok":
                            seg = []
                            for leg in mleg["legs"]:
                                k = leg["k"]
                                s = f"k={k} {leg['decode_tok_s']} tok/s"
                                if mp and k in mp["ks"]:
                                    a = mp["ks"][k]["decode_tok_s"]
                                    if a:
                                        s += f" ({leg['decode_tok_s'] / a:.0%} of banked {a})"
                                seg.append(s)
                            lines.append(
                                f"- GATE-MTP {mid}: "
                                + " | ".join(seg)
                                + " [battery protocol, reference data - not gated]"
                            )
                        else:
                            lines.append(
                                f"- GATE-MTP {mid}: {mleg['status']} - legs not run"
                            )
            else:
                verdict = "PASS" if r["ok"] else "FAIL"
                lines.append(
                    f"- GATE3 (answers) {mid}: {verdict} - {r['score']}"
                    + (
                        ""
                        if r["ok"]
                        else " - failed: "
                        + ", ".join(x["id"] for x in r["rows"] if x["passed"] is False)
                    )
                )
    for r in results.get("manifest", []):
        mid = r.get("model_id", "?")
        if r.get("skipped"):
            lines.append(f"- GATE-M (manifest) {mid}: SKIPPED (non-evidence run)")
        else:
            verdict = "PASS" if r["ok"] else "FAIL"
            lines.append(
                f"- GATE-M (manifest) {mid}: {verdict}"
                + ("" if r["ok"] else f" - {r['status']} (NO MERGE)")
            )
    for r in results.get("complete", []):
        verdict = "PASS" if r["ok"] else "FAIL"
        lines.append(f"- GATE-COMPLETE (row counts): {verdict} - {r['status']}")
    lines.append("")
    lines.append("## gate3 detail")
    for r in results.get("gate3", []):
        lines.append(f"### {r['model_id']}")
        for row in r["rows"]:
            mark = (
                "ok "
                if row["passed"]
                else ("skip" if row["passed"] is None else "FAIL")
            )
            extra = f" - {row['skipped']}" if row.get("skipped") else ""
            lines.append(
                f"- [{mark}] {row['id']} expected `{row['expected']}` got: {row['got']!r}{extra}"
            )
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="HF slug or local dir")
    ap.add_argument("--model-id", help="stable id (defaults to gauntlet entry / slug)")
    ap.add_argument("--gauntlet", action="store_true", help="run all gauntlet models")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--set-pin",
        action="store_true",
        help="store this run's token stream as the pin",
    )
    ap.add_argument(
        "--set-baseline",
        action="store_true",
        help="store this run's speed numbers as the baseline (op act)",
    )
    ap.add_argument(
        "--trace-kernels",
        action="store_true",
        help="record the dispatched kernel inventory in the manifest (extra short traced run; speed gate stays untraced)",
    )
    ap.add_argument(
        "--campaign",
        action="store_true",
        help="R3 (cloudy audit t4098): run the paired in-session base-arm control (B2) via harness/campaign.sh - the harness entrypoint invokes the control, so every battery round carries it (not an opt-in script)",
    )
    ap.add_argument("--test-venv", help="the test-build venv python (for --campaign)")
    ap.add_argument("--test-driver", help="the test-build driver (for --campaign)")
    ap.add_argument("--base-venv", help="the base-build venv python (for --campaign)")
    ap.add_argument("--base-driver", help="the base-build driver (for --campaign)")
    args = ap.parse_args()
    if args.campaign:
        # R3: the harness entrypoint invokes campaign.sh (the B2 control),
        # which carries the driver-digest comparison + the in-session base
        # arm. The faces are the full gauntlet set (test arm + base arm,
        # per face, back-to-back).
        if not (
            args.test_venv and args.test_driver and args.base_venv and args.base_driver
        ):
            print(
                "--campaign requires --test-venv --test-driver --base-venv --base-driver",
                file=sys.stderr,
            )
            sys.exit(2)
        faces = []
        for mm in json.loads((HERE / "gauntlet.json").read_text())["models"]:
            faces.append("{} {}".format(mm["id"], mm["mlx"]))
        r = subprocess.run(
            [
                "bash",
                str(HERE / "campaign.sh"),
                args.out,
                args.test_venv,
                args.test_driver,
                args.base_venv,
                args.base_driver,
            ]
            + faces,
            check=False,
        )
        sys.exit(r.returncode)
    if (args.set_pin or args.set_baseline) and not os.environ.get("OP_APPROVAL"):
        print(
            "pin/baseline setting is an OPERATOR act: set OP_APPROVAL=<order ref> (F1: not a script flag)",
            file=sys.stderr,
        )
        sys.exit(2)

    g = json.loads((HERE / "gauntlet.json").read_text())
    # F16: battery schema validated on load - an invalid battery is a hard stop, not a silent pass
    sc_all = json.loads((BATTERY / "scenarios.json").read_text())
    sc_problems = []
    ids_seen = [s.get("id") for s in sc_all]
    if len(ids_seen) != len(set(ids_seen)):
        sc_problems.append("duplicate scenario ids")
    for s in sc_all:
        if s.get("kind") not in ("exact", "contains"):
            sc_problems.append(f"{s.get('id')}: unknown kind {s.get('kind')!r}")
        if not (s.get("expected") or "").strip():
            sc_problems.append(f"{s.get('id')}: empty expected")
    if sc_problems:
        print("battery schema invalid: " + "; ".join(sc_problems), file=sys.stderr)
        sys.exit(2)
    models = (
        g["models"]
        if args.gauntlet
        else [
            {
                "id": args.model_id or args.model.rsplit("/", 1)[-1],
                "mlx": args.model,
                "chat": True,
            }
        ]
    )
    if not models:
        print(
            "gauntlet model list empty - a run with no models is not a pass (F6)",
            file=sys.stderr,
        )
        sys.exit(2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {
        "gate1": [],
        "gate2": [],
        "gate3": [],
        "mtp": [],
        "manifest": [],
        "gate_lock": [gate_lock_check()],
    }

    for entry in models:
        model_id = entry["id"]
        model, tokenizer, model_dir = load_engine(entry["mlx"])
        model_md5 = model_dir_md5(model_dir)
        revision = None
        if not Path(entry["mlx"]).is_dir():
            try:
                from huggingface_hub import repo_info

                revision = repo_info(entry["mlx"]).commit_sha
            except Exception:  # noqa: BLE001
                revision = "revision unreadable"
        kernels = run_kernel_trace(model_dir) if args.trace_kernels else None
        manifest = write_manifest(
            out, model_id, model_dir, model_md5, kernels, model_revision=revision
        )
        if args.trace_kernels:
            env = manifest["env"]
            env_ok = bool(env.get("rocm_version")) and bool(env.get("gpu_targets"))
            inv_ok = (
                isinstance(kernels, dict)
                and str(kernels.get("_tracer", "")).startswith("rocprof")
                and any(k for k in kernels if not k.startswith("_"))
            )
            m_ok = inv_ok and env_ok
            status = (
                "ok"
                if m_ok
                else "; ".join(
                    [
                        "missing or unparsable kernel inventory" if not inv_ok else "",
                        "driver block incomplete" if not env_ok else "",
                    ]
                ).strip("; ")
                or "incomplete"
            )
            results["manifest"].append(
                {"model_id": model_id, "ok": m_ok, "status": status}
            )
        else:
            results["manifest"].append(
                {"model_id": model_id, "ok": None, "skipped": True}
            )
        g1 = gate1(
            model,
            tokenizer,
            model_id,
            g.get("identity_gen_tokens", g["gen_tokens"]),
            args.set_pin,
            chat=entry["chat"],
            lengths=g.get("identity_lengths", {"idfull": None}),
        )
        results["gate1"].extend(g1)
        prefill_ids = encode(
            tokenizer, (BATTERY / "identity_prompt.txt").read_text(), chat=entry["chat"]
        )
        g2 = gate2(
            model,
            tokenizer,
            model_id,
            prefill_ids,
            g["gen_tokens"],
            g["speed_measures"],
        )
        results["gate2"].append(g2)
        mtp_res = None
        if entry.get("mtp"):
            mtp_res = mtp_gate(
                model, tokenizer, model_id, entry, model_dir, g["speed_measures"]
            )
            results["mtp"].append(mtp_res)
        r3 = gate3(
            model,
            tokenizer,
            entry,
            g.get("scenario_max_tokens", SCENARIO_MAX_TOKENS),
            model_dir,
        )
        r3["model_id"] = model_id
        results["gate3"].append(r3)
        # slice recording (op order 12-08): per-model results land on disk the
        # moment the model completes - incremental reporting, no batched
        # end-of-pass wait. Artifact only - no gate logic change.
        with (out / "slices.jsonl").open("a") as sf:
            sf.write(
                json.dumps(
                    {
                        "model_id": model_id,
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "gate1": g1,
                        "gate2": g2,
                        "gate3": r3,
                        "mtp": mtp_res,
                    }
                )
                + "\n"
            )
        print(
            f"SLICE-DONE {model_id} | g1 {sum(1 for x in g1 if x['ok'])}/{len(g1)}"
            f" | g3 {sum(1 for row in r3['rows'] if row['passed'])}/{sum(1 for row in r3['rows'] if row['passed'] is not None)}"
            f" | dec {g2['decode_tok_s']} tok/s",
            flush=True,
        )
        if args.set_baseline:
            g2 = results["gate2"][-1]
            if g2["ok"] and g2["baseline_state"] in ("unbound",):
                PINS.mkdir(exist_ok=True)
                (PINS / f"{model_id}.speed.json").write_text(
                    json.dumps(
                        {
                            "model_id": model_id,
                            "decode_tok_s": g2["decode_tok_s"],
                            "prefill_tok_s": g2["prefill_tok_s"],
                            "prefill_tokens": g2["prefill_tokens"],
                            "commit": manifest["repo_commit"],
                            "clock": g2.get("clock"),
                            "op_approval": os.environ.get("OP_APPROVAL", ""),
                            "set_utc": time.strftime(
                                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                            ),
                        },
                        indent=1,
                    )
                )
        del model
        try:
            import mlx.core as mx

            mx.metal.clear_cache()
        except Exception:  # noqa: BLE001, S110
            pass

    # F6: vacuous-pass guard - the run must produce the expected number of verdicts
    lengths = g.get("identity_lengths", {"idfull": None})
    expected = {
        "gate1": len(models) * len(lengths),
        "gate2": len(models),
        "gate3": len(models),
    }
    results["complete"] = []
    for gk, exp in expected.items():
        got = len(results[gk])
        results["complete"].append(
            {
                "ok": got == exp,
                "status": (
                    f"{gk}: expected {exp} rows, got {got}"
                    if got != exp
                    else f"{gk}: {exp}/{exp} rows present"
                ),
            }
        )
    if args.trace_kernels:
        non_skip = [m for m in results["manifest"] if not m.get("skipped")]
        results["complete"].append(
            {
                "ok": len(non_skip) == len(models),
                "status": f"gate-M: expected {len(models)} manifest rows, got {len(non_skip)}",
            }
        )

    write_report(out, results)
    print(f"report: {out / 'report.md'}")
    judged = [
        r
        for coll in (
            results["gate1"],
            results["gate2"],
            results["gate3"],
            results.get("manifest", []),
            results.get("gate_lock", []),
            results.get("complete", []),
        )
        for r in coll
        if r.get("ok") is not None
    ]
    all_ok = len(judged) > 0 and all(r["ok"] for r in judged)
    print("GATES:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
