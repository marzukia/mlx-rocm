#!/usr/bin/env python3
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r197-accumulation-order"
SOURCE = Path(os.environ.get("R197_SOURCE", "/tmp/r197-remote"))
REFERENCE_COMMIT = "f10ff3b6aa41c29f3364f78391656225113374af"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub_text(data):
    text = data.decode("utf-8")
    replacements = []
    for original, replacement, label in (
        ("/home/" + "and" + "ryo", "<HOME>", "private_operational_identifier"),
        ("/mnt/" + "models", "<MODELS>", "guest_models_path"),
        ("mar" + "zuki-" + "thebox", "<HOST>", "hostname"),
    ):
        if original in text:
            replacements.append(label)
            text = text.replace(original, replacement)
    return text, replacements


def filter_traces(src, dst):
    files = list((src / "traces").rglob("*kernel_trace.csv"))
    if not files:
        return None
    selected = []
    source_hashes = {}
    for path in files:
        source_hashes[path.name.replace("mar" + "zuki-" + "thebox", "<HOST>")] = sha(
            path
        )
        with path.open(errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                continue
            for row in reader:
                name = row.get("Kernel_Name", "")
                if any(
                    token in name
                    for token in (
                        "flash_attn_ext_f16",
                        "flash_attn_tile",
                        "flash_attn_ext_vec",
                        "mul_mat_q<",
                        "mul_mat_vec_q<",
                    )
                ):
                    selected.append(row)
    if not selected:
        raise RuntimeError(f"no kernel rows selected in {src}")
    fieldnames = list(selected[0].keys())
    with (dst / "kernel_trace.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)
    manifest = {
        "reference_commit": REFERENCE_COMMIT,
        "source_trace_sha256": source_hashes,
        "filtered_rows": len(selected),
        "filter": "attention and matrix-projection kernel rows",
    }
    (dst / "trace-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def main():
    manifest = {
        "scope": "derived text only; raw response/request/array bytes copied unchanged",
        "files": [],
    }
    for label in ("C4", "C8"):
        src = SOURCE / "runs" / label
        dst = OUT / "runs" / label
        dst.mkdir(parents=True, exist_ok=True)
        for name in (
            "response.json",
            "request.json",
            "scores.npy",
            "generated_ids.json",
        ):
            shutil.copyfile(src / name, dst / name)
        for name in ("metadata.json", "server.log"):
            original = (src / name).read_bytes()
            text, replacements = scrub_text(original)
            (dst / name).write_text(text)
            manifest["files"].append(
                {
                    "path": f"runs/{label}/{name}",
                    "original_sha256": hashlib.sha256(original).hexdigest(),
                    "scrubbed_sha256": sha(dst / name),
                    "replacements": replacements,
                }
            )
        filter_traces(src, dst)
    for name in ("provenance.json", "summary.json"):
        original = (SOURCE / name).read_bytes()
        text, replacements = scrub_text(original)
        (OUT / name).write_text(text)
        manifest["files"].append(
            {
                "path": name,
                "original_sha256": hashlib.sha256(original).hexdigest(),
                "scrubbed_sha256": sha(OUT / name),
                "replacements": replacements,
            }
        )
    (OUT / "scrub-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(f"packaged runs=2 manifest_files={len(manifest['files'])}")


if __name__ == "__main__":
    main()
