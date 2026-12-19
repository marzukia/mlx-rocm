#!/usr/bin/env python3
"""LEG RE-RANK llama31 stability check (the op 22:0xZ order): 3 clean
replications of the 8K prefill wall (the 2416/2516 class: 8192/3415 =
2416 ms, 8192/3256 = 2516 ms - the 2 known replications, the 4% spread),
confirm whether the value is stable (the known pin row, the determinism
item stays open). The 8K prompt = the identity text repeated to the
8192-token class (the max-position prefill). NO SPEED SENTENCE (the
standing instrument rule).
usage: epref8k_driver.py <model_id> <model_src>
"""
import sys, os, time
sys.path.insert(0, os.path.expanduser("~/mlx-rocm/harness"))
os.chdir(os.path.expanduser("~/mlx-rocm"))
import run as R

model_id, model_src = sys.argv[1], sys.argv[2]
model, tok, md = R.load_engine(model_src)
text = (R.BATTERY / "identity_prompt.txt").read_text()
base_ids = R.encode(tok, text, chat=True)
# the 8K prompt (the identity text repeated to the 8192-token class)
ids = list(base_ids)
while len(ids) < 8192:
    ids = ids + list(base_ids)
ids = ids[:8192]
print("B-EPREF8K-START %s prompt_tokens=%d (the 8K class, the 2416/2516 stability check)" % (model_id, len(ids)), flush=True)
R.identity_run(model, tok, ids, 8)   # the warmup, unmeasured
walls = []
for i in range(3):
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 1)
    walls.append(time.perf_counter() - t0)
med = sorted(walls)[1]
mn = min(walls)
print("B-EPREF8K-RESULT %s walls_ms=%s median=%.1f min=%.1f tok_s=%.2f (the 3 clean replications, the 2416/2516 class: stable if the spread is < the 4% class, the known pin row, the determinism item stays open)" % (
    model_id, ["%.1f" % (w * 1000) for w in walls], med * 1000, mn * 1000, len(ids) / med), flush=True)
print("B-EPREF8K-DONE", flush=True)
