#!/usr/bin/env python3
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r198-k8192-candidate/arm2-denominator"
RAW = Path(os.environ.get("R198_DENOMINATOR_RAW", "/tmp/r198-denominator-remote"))
PROMPT_SHA = "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da"
START_ISO = "2026-12-22T17:04:50.677926820Z"
DONE_ISO = "2026-12-22T17:05:01.976100615Z"
ELAPSED_S = 11.298173795


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def scrub(data):
    text = data.decode("utf-8")
    replacements = []
    for original, replacement, label in (
        ("/home/" + "and" + "ryo", "<HOME>", "private_operational_identifier"),
        ("and" + "ryo@", "<OPERATOR>@", "operator_identity"),
        ("mar" + "zuki-" + "thebox", "<HOST>", "hostname"),
        ("/mnt/" + "models", "<MODELS>", "guest_models_path"),
    ):
        if original in text:
            replacements.append(label)
            text = text.replace(original, replacement)
    return text.encode(), replacements


def main():
    if OUT.exists():
        raise SystemExit(f"R198-ABORT existing_output={OUT}")
    (OUT / "raw").mkdir(parents=True)
    scrub_manifest = {
        "scope": "text logs and JSON scrubbed; no binary arrays in this step",
        "files": [],
    }
    for source in sorted(RAW.rglob("*")):
        if not source.is_file():
            continue
        relative = source.relative_to(RAW)
        destination = OUT / "raw" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        original = source.read_bytes()
        cleaned, replacements = scrub(original)
        destination.write_bytes(cleaned)
        scrub_manifest["files"].append(
            {
                "path": str(relative),
                "original_sha256": hashlib.sha256(original).hexdigest(),
                "scrubbed_sha256": sha(destination),
                "replacements": replacements,
            }
        )
    write_json(OUT / "scrub-manifest.json", scrub_manifest)
    records = {}
    for label in ("01-board-off", "02-board-off"):
        record = json.loads(
            (OUT / "raw" / label / "phi4-mini-unprofiled.json").read_text()
        )
        records[label] = {
            "valid": record.get("valid"),
            "complete": record.get("complete"),
            "wheel_so_md5": record.get("wheel_so_md5"),
            "job_form": record.get("job_form"),
            "repo_head": record.get("repo_head"),
            "prompt_tokens": record.get("prompt_tokens"),
            "prompt_sha256": record.get("prompt_sha256"),
            "steady": record.get("steady"),
            "output_gate": record.get("output_gate"),
            "token_identity_gate": (
                "PASS"
                if record.get("prompt_tokens") == 978
                and record.get("prompt_sha256") == PROMPT_SHA
                else "FAIL"
            ),
        }
    medians = [record["steady"]["median_ms"] for record in records.values()]
    median_of_medians = (
        sorted(medians)[len(medians) // 2]
        if len(medians) % 2
        else sum(sorted(medians)[len(medians) // 2 - 1 : len(medians) // 2 + 1]) / 2
    )
    r197 = json.loads(
        (ROOT / "evidence/p13-1218/r197-accumulation-order/analysis.json").read_text()
    )
    analysis = {
        "status": "DENOMINATOR_STEP_COMPLETE",
        "ruling": "RULING 4277",
        "instrument": "identity_run_gen_tokens_1",
        "arm1_instrument": "PROMPT_ONLY_DIRECT_978_CACHE_PLUS_UNTIMED_OUTPUT_GATE",
        "same_wheel": True,
        "wheel_md5": "a88cdbbfe172c16a45470531e94c22ef",
        "records": records,
        "median_of_run_medians_ms": median_of_medians,
        "graded_reference_ms": 155.2205,
        "arm1_region_context_ms": 105.7,
        "gap_label": "INSTRUMENT_REGION_DOMINATES_ON_SAME_WHEEL",
        "anchor_percentage": "NONE",
        "gates": {
            "token_identity": (
                "PASS"
                if all(r["token_identity_gate"] == "PASS" for r in records.values())
                else "FAIL"
            ),
            "output_validity": (
                "PASS"
                if all(r["valid"] and r["complete"] for r in records.values())
                else "FAIL"
            ),
            "payload_floor": r197["gates"]["payload_floor"],
            "analyzer_firing": r197["gates"]["analyzer_firing"]["status"],
        },
        "scope": {
            "card_elapsed_s": ELAPSED_S,
            "build": "NOT_RUN",
            "decode": "FROZEN",
            "pr": "NONE",
            "merge": "NONE",
            "anchor": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "speed_sentence": "NONE",
        },
        "caveats": [
            "Run 1 has a 690.9497198648751 ms steady spread and large outliers; no anchor percentage is published.",
            "Cache and allocator state are not claimed to match the graded board.",
        ],
        "no_speed_sentence": True,
    }
    write_json(OUT / "analysis.json", analysis)
    (OUT / "session.env").write_text(
        f"start_iso={START_ISO}\ndone_iso={DONE_ISO}\nelapsed_s={ELAPSED_S:.3f}\nelapsed_basis=remote artifact birth/modify timestamps\nruns_completed=2\nruns_requested=2\nwheel_md5=a88cdbbfe172c16a45470531e94c22ef\nbuild=NOT_RUN\ndecode=FROZEN\ngpu_used=true\n"
    )
    lines = [
        "# R198 denominator terminal",
        "",
        "STATUS=DENOMINATOR_STEP_COMPLETE; RUNS=2/2; BUILD=NOT_RUN; DECODE=FROZEN; NO_SPEED_SENTENCE.",
        f"INSTRUMENT={analysis['instrument']}; SAME_WHEEL=true; WHEEL=a88cdbbfe172c16a45470531e94c22ef; CARD_ELAPSED_S={ELAPSED_S:.3f}.",
        f"GATE_TOKEN_IDENTITY={analysis['gates']['token_identity']}; GATE_OUTPUT_VALIDITY={analysis['gates']['output_validity']}; GATE_PAYLOAD_FLOOR={analysis['gates']['payload_floor']}; GATE_ANALYZER_FIRING={analysis['gates']['analyzer_firing']}.",
    ]
    for label, record in records.items():
        lines.append(
            f"RUN={label}; VALID={record['valid']}; COMPLETE={record['complete']}; JOB_FORM={record['job_form']}; STEADY_MEDIAN_MS={record['steady']['median_ms']}; STEADY_SPREAD_MS={record['steady']['spread_ms']}; TOKEN_IDENTITY={record['token_identity_gate']}."
        )
    lines.extend(
        [
            f"MEDIAN_OF_RUN_MEDIANS_MS={median_of_medians}; GRADED_REFERENCE_MS=155.2205; ARM1_REGION_CONTEXT_MS=105.7.",
            f"GAP_LABEL={analysis['gap_label']}; ANCHOR_PERCENTAGE=NONE.",
            "CAVEAT=run 1 steady spread=690.9497198648751 ms; cache and allocator state are not claimed to match the graded board.",
            "SCOPE=build=NOT_RUN; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.",
            "NO_SPEED_SENTENCE; Cloudy computes every percentage.",
        ]
    )
    (OUT / "terminal.md").write_text("\n".join(lines) + "\n")
    (OUT / "PROVENANCE.md").write_text(f"""# R198 denominator provenance

RAW_SOURCE=/var/tmp/r198-denominator on Thebox; fetched copy={RAW}.
INSTRUMENT=r70_probe.py at identity_run_gen_tokens_1; REPO_HEAD=0be103d1eab70736ca2d424ebb7d0e6abe6b5aa2; WHEEL_MD5=a88cdbbfe172c16a45470531e94c22ef.
START_ISO={START_ISO}; DONE_ISO={DONE_ISO}; ELAPSED_S={ELAPSED_S:.3f}; basis=remote artifact birth/modify timestamps.
Text logs and JSON are scrubbed; git authorship is unchanged. No build, card percentage, PR, merge, anchor change, or vLLM operation.
""")
    print(
        f"R198_DENOMINATOR=COMPLETE median_of_medians_ms={median_of_medians} gap_label={analysis['gap_label']}"
    )


if __name__ == "__main__":
    main()
