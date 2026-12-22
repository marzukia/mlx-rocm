#!/usr/bin/env python3
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r197-accumulation-order"
SOURCE = Path(os.environ.get("R197_SOURCE", "/tmp/r197-remote"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = {"scope": "derived text only; raw response/request/array bytes copied unchanged", "files": []}
    for label in ("C4", "C8"):
        src = SOURCE / "runs" / label
        dst = OUT / "runs" / label
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("response.json", "request.json", "scores.npy", "generated_ids.json"):
            shutil.copyfile(src / name, dst / name)
        for name in ("metadata.json", "server.log"):
            original = (src / name).read_bytes()
            text = original.decode("utf-8").replace("/home/" + "and" + "ryo", "<HOME>")
            (dst / name).write_text(text)
            manifest["files"].append({"path": f"runs/{label}/{name}", "original_sha256": hashlib.sha256(original).hexdigest(),
                                      "scrubbed_sha256": sha(dst / name), "replacements": ["private_operational_identifier"]})
    for name in ("provenance.json", "summary.json"):
        original = (SOURCE / name).read_bytes()
        text = original.decode("utf-8").replace("/home/" + "and" + "ryo", "<HOME>")
        (OUT / name).write_text(text)
        manifest["files"].append({"path": name, "original_sha256": hashlib.sha256(original).hexdigest(),
                                  "scrubbed_sha256": sha(OUT / name), "replacements": ["private_operational_identifier"]})
    (OUT / "scrub-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"packaged runs=2 manifest_files={len(manifest['files'])}")


if __name__ == "__main__":
    main()
