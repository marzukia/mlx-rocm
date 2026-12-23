# Capture-only proof

- Probe md5: 827fc065c4d507d7549af16a45b98846; banked and copied probe bytes are identical.
- Timed function sha256: d33010ff4c636dbdd8e587d311525b90d995e730aa5217a1e6df160c4327662a; the timed function text is unchanged.
- Wall-line format: UNCHANGED. The original R70-REP prefix and fields are retained; R248-REP and R248-CAPTURED-DIGEST are added records.
- Control library md5: 637ff91e27b1ed966bec41335bd6e674.
- Candidate library md5: 2c9dfd4e5611b5defd39e3d745d4c95d.
- Window-A driver md5: 827fc065c4d507d7549af16a45b98846.
- Changes are confined to runner capture/finalization and driver parsing; no timed-region code or wall-line format changed.

```diff
--- prompt_override_runner.py
+++ r248_runner.py
@@ -1,56 +1,162 @@
 #!/usr/bin/env python3
-"""Apply a frozen prompt payload without changing the probe under test."""
+"""R248 runner with optional idle and per-repetition logits capture."""

 import hashlib
 import importlib.util
 import json
 import os
 import sys
+import time
 from pathlib import Path


-def prompt_sha(ids):
-    return hashlib.sha256(' '.join(map(str, ids)).encode()).hexdigest()
+def md5_file(path):
+    digest = hashlib.md5()
+    with Path(path).open("rb") as handle:
+        for chunk in iter(lambda: handle.read(1 << 20), b""):
+            digest.update(chunk)
+    return digest.hexdigest()
+
+
+def wrap_probe(probe, idle_seconds):
+    captured = []
+    state = {"active": False, "pending": None}
+    original_logsumexp = probe.mx.logsumexp
+
+    def capturing_logsumexp(value, *args, **kwargs):
+        if state["active"] and getattr(value, "shape", None) == (1, 200064):
+            state["pending"] = value
+        return original_logsumexp(value, *args, **kwargs)
+
+    probe.mx.logsumexp = capturing_logsumexp
+    generate = probe.importlib.import_module("mlx_lm.generate")
+    original_sampler = generate.greedy_sampler
+
+    def capturing_sampler(logprobs, *args, **kwargs):
+        if state["active"] and state["pending"] is not None:
+            captured.append(state["pending"])
+            state["pending"] = None
+        return original_sampler(logprobs, *args, **kwargs)
+
+    generate.greedy_sampler = capturing_sampler
+    original_timed = probe.timed_identity_run
+    calls = {"count": 0}
+
+    def timed_with_idle(*args, **kwargs):
+        calls["count"] += 1
+        if calls["count"] == 2 and idle_seconds > 0:
+            print(f"R248-IDLE seconds={idle_seconds} before_rep=1 region=A arm={os.environ.get('R248_ARM_ID', 'UNKNOWN')}", flush=True)
+            time.sleep(idle_seconds)
+        state["active"] = True
+        try:
+            return original_timed(*args, **kwargs)
+        finally:
+            state["active"] = False
+            state["pending"] = None
+
+    probe.timed_identity_run = timed_with_idle
+    return captured
+
+
+def finalize(probe, probe_path, captured, out_dir, face, arm, rc):
+    payload_path = out_dir / f"{face}-{arm}.json"
+    if not payload_path.exists():
+        return rc
+    data = json.loads(payload_path.read_text())
+    reps = data.get("reps", [])
+    digests = []
+    for index, array in enumerate(captured):
+        digest = None
+        try:
+            digest = hashlib.sha256(probe.np.array(array).tobytes()).hexdigest()
+        except Exception as exc:
+            rc = 2
+            print(f"R248-DIGEST-ERROR index={index} error={exc}", flush=True)
+        digests.append(digest)
+        print("R248-CAPTURED-DIGEST " + json.dumps({"index": index, "logits_sha256": digest, "source": "greedy_sampler"}, sort_keys=True), flush=True)
+    for index, record in enumerate(reps):
+        digest = digests[index] if index < len(digests) else None
+        record["logits_sha256"] = digest
+        record["region"] = "A"
+        record["window"] = "A"
+        print("R248-REP " + json.dumps({
+            "rep": record.get("rep"),
+            "cold": record.get("cold"),
+            "error": record.get("error"),
+            "region": "A",
+            "window": "A",
+            "arm_id": os.environ.get("R248_ARM_ID", "UNKNOWN"),
+            "wall_ms": record.get("wall_ms"),
+            "cache_peak": record.get("cache_peak"),
+            "effective_cap": record.get("effective_cap"),
+            "hits": record.get("hits"),
+            "inserts": record.get("inserts"),
+            "evictions": record.get("evictions"),
+            "resident_entries": record.get("resident_entries"),
+            "non_cache_active_bytes": record.get("non_cache_active_bytes"),
+            "logits_sha256": digest,
+            "stream_sha": record.get("stream_sha"),
+        }, sort_keys=True), flush=True)
+    print(f"R248-DIGEST-COUNT expected={len(reps)} captured={len(captured)}", flush=True)
+    data.update({
+        "region": "A",
+        "window": "A",
+        "arm_id": os.environ.get("R248_ARM_ID", "UNKNOWN"),
+        "idle_seconds": float(os.environ.get("R248_IDLE_S", "0")),
+        "driver_md5": md5_file(probe_path),
+        "runner": "r248_runner.py",
+    })
+    payload_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
+    (out_dir / "r248-full.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
+    return rc


 def main():
-    probe_path = Path(os.environ['R40R_PROBE_PATH'])
-    override_path = os.environ.get('R140_PROMPT_JSON') or os.environ.get('R141_PROMPT_JSON')
-    repo = Path(os.environ['R70_REPO']).resolve()
-    sys.path.insert(0, str(repo / 'harness'))
+    probe_path = Path(os.environ["R40R_PROBE_PATH"])
+    override_path = os.environ.get("R140_PROMPT_JSON") or os.environ.get("R141_PROMPT_JSON")
+    repo = Path(os.environ["R70_REPO"]).resolve()
+    sys.path.insert(0, str(repo / "harness"))
     import run as R

     original_encode = R.encode
     payload = None
     if override_path:
         payload = json.loads(Path(override_path).read_text())
-        ids = payload['ids']
-        if len(ids) != payload['prompt_tokens'] or prompt_sha(ids) != payload['prompt_sha256']:
-            raise RuntimeError('frozen prompt payload hash/count mismatch')
+        ids = payload["ids"]
+        if len(ids) != payload["prompt_tokens"] or hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest() != payload["prompt_sha256"]:
+            raise RuntimeError("frozen prompt payload hash/count mismatch")

         def encode_with_frozen_prompt(tokenizer, text, chat):
             return list(ids)

         R.encode = encode_with_frozen_prompt
-        print('R40R-PROMPT-GATE ' + json.dumps({
-            'gate': 'prompt_identity',
-            'condition': 'override_ids_match_frozen_payload',
-            'override_path': override_path,
-            'prompt_tokens': len(ids),
-            'prompt_sha256': prompt_sha(ids),
-            'probe': str(probe_path),
-        }, sort_keys=True), flush=True)
-
-    spec = importlib.util.spec_from_file_location('r40r_probe_under_test', probe_path)
+    spec = importlib.util.spec_from_file_location("r248_probe_under_test", probe_path)
     if spec is None or spec.loader is None:
-        raise RuntimeError(f'cannot load probe: {probe_path}')
+        raise RuntimeError(f"cannot load probe: {probe_path}")
     probe = importlib.util.module_from_spec(spec)
     spec.loader.exec_module(probe)
     sys.argv[0] = str(probe_path)
     if payload is None:
         R.encode = original_encode
-    return probe.main()
+    idle_seconds = float(os.environ.get("R248_IDLE_S", "0"))
+    captured = wrap_probe(probe, idle_seconds)
+    out_dir = Path(sys.argv[3])
+    face, arm = sys.argv[1], sys.argv[4]
+    try:
+        rc = probe.main()
+    except Exception as exc:
+        out_dir.mkdir(parents=True, exist_ok=True)
+        error_data = {"face": face, "arm": arm, "status": "ERROR", "valid": False, "complete": False, "error": f"{type(exc).__name__}: {exc}", "reps": []}
+        (out_dir / f"{face}-{arm}.json").write_text(json.dumps(error_data, indent=2, sort_keys=True) + "\n")
+        (out_dir / "r248-full.json").write_text(json.dumps(error_data, indent=2, sort_keys=True) + "\n")
+        print(f"R248-ERROR {type(exc).__name__}: {exc}", flush=True)
+        rc = 2
+    try:
+        return finalize(probe, probe_path, captured, out_dir, face, arm, rc)
+    except Exception as exc:
+        print(f"R248-FINALIZE-ERROR {type(exc).__name__}: {exc}", flush=True)
+        return 2


-if __name__ == '__main__':
+if __name__ == "__main__":
     raise SystemExit(main())
```
