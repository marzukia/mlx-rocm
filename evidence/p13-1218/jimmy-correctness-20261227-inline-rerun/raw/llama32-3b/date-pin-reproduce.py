import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("INLINE_REPO", "/var/tmp/jimmy-inline-build-src"))
sys.path.insert(0, str(REPO / "harness"))
import run as R

MODEL = "<home>/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e"
OUT = Path("/var/tmp/jimmy-inline-seven-r1/llama32-3b")

model, tok, resolved = R.load_engine(MODEL)
text = (REPO / "harness/battery/identity_prompt.txt").read_text()
prompt_file_sha = hashlib.sha256(text.encode()).hexdigest()


def render(date_string=None):
    kwargs = {"add_generation_prompt": True, "tokenize": False}
    if date_string is not None:
        kwargs["date_string"] = date_string
    rendered = tok.apply_chat_template([{"role": "user", "content": text}], **kwargs)
    ids = tok.encode([rendered])[0]
    return len(ids), hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()


results = {}
for label, ds in (
    ("pinned_banked_day", "26 Dec 2026"),
    ("pinned_current_day", "27 Dec 2026"),
):
    n, sha = render(ds)
    results[label] = {"date_string": ds, "prompt_tokens": n, "prompt_sha256": sha}
    print(f"REPRO {label} date_string={ds} tokens={n} sha={sha}", flush=True)

n, sha = render()
results["unpinned_control"] = {"prompt_tokens": n, "prompt_sha256": sha}
print(f"REPRO unpinned_control tokens={n} sha={sha}", flush=True)

payload = {
    "face": "llama32-3b",
    "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "python": sys.executable,
    "model_src": MODEL,
    "resolved_model": str(resolved),
    "repo": str(REPO),
    "prompt_file": str(REPO / "harness/battery/identity_prompt.txt"),
    "prompt_file_sha256": prompt_file_sha,
    "expected_banked": {
        "prompt_tokens": 1022,
        "prompt_sha256": "913107d2dce66be9d38cb22edce4168530140319d50dfd447c401b300de1ff18",
    },
    "inline_error_sha": "b1dff6dfe32c1e92df50917e290c3dc9f0bf008f30d3a14b55c3c2602f3ab9e9",
    "results": results,
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "date-pin-reproduction.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n"
)
print("REPRO_DONE", flush=True)
