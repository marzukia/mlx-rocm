#!/usr/bin/env python3
"""llama.cpp parity arm (goal 2): the SAME gauntlet, same prompts, GGUF Q4_K_M, greedy.

Purpose: model-vs-backend adjudication. If llama.cpp (a different engine, same
weights class) produces the same degeneration or the same answer miss on an
identical prompt, the miss is MODEL class; if it does not, it is BACKEND class.

Output: report-llama.md — rows parallel to the harness report:
scenarios (got/pass), identity stream (diversity), prefill/decode tok/s.

Usage (on the box, with a llama.cpp build):
  python3 llama_arm.py --gguf-repo Qwen/Qwen2.5-0.5B-Instruct-GGUF --model-id qwen25-0.5b --out reports/parity
LLAMA_CLI env overrides the binary; default = llama-cli on PATH.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BATTERY = HERE / "battery"
_G = json.loads((HERE / "gauntlet.json").read_text())
GEN_TOKENS = _G.get("identity_gen_tokens", 1024)
SCENARIO_MAX = _G.get("scenario_max_tokens", 1024)


def llm_cli():
    return os.environ.get("LLAMA_CLI", "llama-cli")


def download_gguf(repo):
    from huggingface_hub import hf_hub_download, list_repo_tree

    files = [f.rfilename for f in list_repo_tree(repo, recursive=False)]
    q4 = [f for f in files if "Q4_K_M" in f and f.endswith(".gguf")]
    pick = (q4 or [f for f in files if f.endswith(".gguf")])[0]
    return hf_hub_download(repo, pick)


def run_llama(gguf, prompt, n_tokens, extra=None):
    prompt_file = Path(tempfile.mkdtemp(prefix="llama-arm-")) / f"prompt_{n_tokens}.txt"
    prompt_file.write_text(prompt)
    cmd = [
        llm_cli(),
        "-m",
        gguf,
        "-f",
        str(prompt_file),
        "-n",
        str(n_tokens),
        "--temp",
        "0",
        "--no-display-prompt",
        "-v",
    ]
    if extra:
        cmd += extra
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=1800, check=False
    )
    prompt_file.unlink(missing_ok=True)
    return parse(proc.stdout + "\n" + proc.stderr)


def parse(output):
    """Generated text (last chunk after the prompt echo) + timings."""
    m_prompt = re.search(r"prompt eval time\s*=\s*([\d.]+) ms / (\d+) tokens", output)
    m_eval = re.search(
        r"(?<!prompt )eval time\s*=\s*([\d.]+) ms / (\d+) tokens", output
    )
    timings = None
    if m_prompt and m_eval:
        timings = {
            "prefill_tok_s": round(
                int(m_prompt.group(2)) / (float(m_prompt.group(1)) / 1000), 1
            ),
            "decode_tok_s": round(
                int(m_eval.group(2)) / max(float(m_eval.group(1)) / 1000, 1e-9), 1
            ),
            "prefill_ms": float(m_prompt.group(1)),
            "eval_ms": float(m_eval.group(1)),
            "prefill_tokens": int(m_prompt.group(2)),
            "eval_tokens": int(m_eval.group(2)),
        }
    # Generated text = stdout between the prompt marker line ("> ...") and the
    # "[ Prompt:" timing summary. The interactive CLI splices its loading spinner,
    # banner and command help into stdout around the generation, so slicing on
    # those markers keeps the arm clean on any recent llama.cpp build.
    start = None
    for m in re.finditer(r"^> .*\n", output, re.MULTILINE):
        start = m.end()
        break
    end_m = re.search(r"^\[ Prompt:", output, re.MULTILINE)
    if start is not None:
        gen = output[start : end_m.start()] if end_m else output[start:]
    else:
        gen = output.split("llama_print_timings", 1)[0]
    return gen.strip(), timings


def diversity(text):
    words = re.findall(r"\w+", text.lower())
    return len(set(words)) if words else 0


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-repo", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--chat",
        action="store_true",
        help="instruct model (template applied via embedded GGUF template)",
    )
    ap.add_argument(
        "--short-seed",
        action="store_true",
        help="also probe short-seed collapse: the SAME closed 128-token "
        "vector the engine gate builds (template parity, v1.5)",
    )
    ap.add_argument(
        "--hf-repo",
        default=None,
        help="HF repo for the parity tokenizer: --short-seed needs it to "
        "build the closed vector (chat_closed_ids recipe); without it "
        "the legacy text[:550] raw feed runs (NOT vector-matched)",
    )
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gguf = download_gguf(args.gguf_repo)
    # llama.cpp >= b5000 dropped the -chat CLI flag; instruct GGUFs carry an embedded chat template that llama-cli applies automatically.
    extra = ["-t", str(args.threads)]
    try:
        cli_ver = (
            subprocess.run(
                [llm_cli(), "--version"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            .stdout.strip()
            .splitlines()[:1]
        )
    except Exception:  # noqa: BLE001
        cli_ver = ["version unreadable"]
    gguf_md5 = hashlib.md5(Path(gguf).read_bytes()).hexdigest()
    lines = [
        f"# llama.cpp parity arm - {args.model_id}",
        f"gguf: {args.gguf_repo} ({Path(gguf).name}, md5 {gguf_md5})",
        f"llama-cli: {cli_ver}",
        "",
        "- engine: llama-cli, temp=0 (greedy), same battery files",
        "",
    ]

    # identity: full text, greedy
    text = (BATTERY / "identity_prompt.txt").read_text()
    gen, timings = run_llama(gguf, text, GEN_TOKENS, extra)
    div = diversity(gen)
    lines += [
        (
            f"- IDENTITY (full, gen {GEN_TOKENS}): {'PASS' if div >= 0.2 * max(len(gen.split()), 1) else 'FAIL'} "
            f"- unique-word ratio {div}/{max(len(gen.split()), 1)}"
        )
    ]
    if args.short_seed:
        if args.hf_repo:
            # template parity (op 12-09, v1.5): feed the content segment of the SAME
            # closed 128-token vector the engine gate builds (run.chat_closed_ids,
            # same K selection). llama-cli's GGUF-embedded template closes it, so the
            # model sees exactly open + K content + close on both arms. The legacy
            # text[:550] raw feed and the gate's full_ids[:128] open-cut were DIFFERENT
            # vectors - the 12-08 "clean llama / degenerate engine" comparison was
            # prompt-mismatched (phi4: the closed form is clean on both arms).
            from run import chat_closed_ids
            from transformers import AutoTokenizer

            htok = AutoTokenizer.from_pretrained(args.hf_repo)
            target = _G.get("identity_lengths", {}).get("id128", 128)
            _ids, seed_text = chat_closed_ids(htok, text, target)
            seed_note = (
                f"closed {target}-tok vector (gate-matched; GGUF template closes)"
            )
        else:
            seed_text = text[:550]
            seed_note = "legacy text[:550] raw (NOT vector-matched - pass --hf-repo)"
        gen_s, _ = run_llama(gguf, seed_text, GEN_TOKENS, extra)
        div_s = diversity(gen_s)
        words_s = max(len(gen_s.split()), 1)
        lines.append(
            f"- IDENTITY-SHORT ({seed_note}, gen {GEN_TOKENS}): {'PASS' if div_s >= 0.2 * words_s else 'FAIL'} "
            f"- unique-word ratio {div_s}/{words_s}"
        )
    if timings:
        lines.append(
            f"- GATE2-LLAMA: prefill {timings['prefill_tok_s']} tok/s, decode {timings['decode_tok_s']} tok/s"
        )
    lines.append("")

    # scenarios
    needle = {
        "@NEEDLE_A@": (BATTERY / "needle_a.txt").read_text().strip(),
        "@NEEDLE_B@": (BATTERY / "needle_b.txt").read_text().strip(),
    }
    thinking = next(
        (
            m.get("thinking", "none")
            for m in _G["models"]
            if m["gguf"] in (args.gguf_repo, gguf)
        ),
        "none",
    )
    # image scenarios (gate v0, GATE-CHANGELOG v1.2): mmproj required -
    # absent = text-only parity + recorded gap (cloudy order 12-08)
    mmproj = None
    try:
        from huggingface_hub import hf_hub_download, list_repo_tree

        mmfiles = [
            f.rfilename
            for f in list_repo_tree(args.gguf_repo, recursive=False)
            if "mmproj" in f.rfilename.lower() and f.rfilename.endswith(".gguf")
        ]
        if mmfiles:
            mmproj = hf_hub_download(args.gguf_repo, mmfiles[0])
    except Exception as e:  # noqa: BLE001
        mmproj = None
        print(f"mmproj lookup failed: {str(e)[:120]}")
    for s in json.loads((BATTERY / "scenarios.json").read_text()):
        prompt = (
            s["prompt"]
            .replace("@NEEDLE_A@", needle["@NEEDLE_A@"])
            .replace("@NEEDLE_B@", needle["@NEEDLE_B@"])
        )
        if s.get("image"):
            if mmproj is None:
                lines.append(
                    f"- [skip] {s['id']} image gate: no mmproj in {args.gguf_repo} (gap recorded)"
                )
                continue
            img = BATTERY / "images" / s["image"]
            got, _ = run_llama(
                gguf,
                prompt,
                SCENARIO_MAX,
                extra + ["--image", str(img), "--mmproj", str(mmproj)],
            )
            want = s["expected"].strip().lower()
            passed = (
                (got.strip().lower() == want)
                if s["kind"] == "exact"
                else (want in got.lower())
            )
            lines.append(
                f"- [{'ok ' if passed else 'FAIL'}] {s['id']} expected `{s['expected']}` got: {got[:200]!r}"
            )
            continue
        got, _ = run_llama(gguf, prompt, SCENARIO_MAX, extra)
        want = s["expected"].strip().lower()
        got_clean = re.sub(r"<[^>]+>", " ", got).strip().lower()
        if s["kind"] == "exact":
            graded = (
                re.sub(r"<[^>]+>", " ", answer_segment(got, thinking)).strip().lower()
            )
            passed = graded == want
        else:
            passed = want in got_clean
        lines.append(
            f"- [{'ok ' if passed else 'FAIL'}] {s['id']} expected `{s['expected']}` got: {got[:200]!r}"
        )

    (out / "report-llama.md").write_text("\n".join(lines))
    print(f"llama parity report: {out / 'report-llama.md'}")


if __name__ == "__main__":
    main()
