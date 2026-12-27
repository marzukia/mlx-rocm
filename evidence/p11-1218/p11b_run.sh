#!/bin/bash
# P11b (cloudy pre-ruling, 1 run, ~15 s of card): the k=8 arm again ON
# THE STAMPED GPU BUILD. The a1 k8 arm was a CPU build (fresh cmake
# without the HIP flags; offload 0/0, the gate caught it; the 48 s is
# on the record as the wrong-vehicle instrument cost).
# DRY pre-flight: the RESOLVED command line per arm + the server
# binary's md5 per arm. The run does not count unless the offload line
# appears AND the md5 matches the stamped build
# (2ce781e4ce56be56c8bb7c9539676599; if the rebuild md5 differs, it is
# stated - the offload gate + the [cap]/per-op counts are the
# functional discriminators).
# Carry: the per-op line count, the wall pair, the coverage + remainder
# lines, the ops-seen vs ops-expected arithmetic.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p11b}
OUT=${OUT-$BASE/a$ATTEMPT}
SERVER_K8=${SERVER_K8-$HOME/llama.cpp/build-rocm-p11b/bin/llama-server}
M=${M-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}
STAMPED_MD5=${STAMPED_MD5-2ce781e4ce56be56c8bb7c9539676599}
BANKED_UNPATCHED_WALL_MS=${BANKED_UNPATCHED_WALL_MS-2358.24}
BANKED_K1_COST_MS=${BANKED_K1_COST_MS-1091.10}

if [ "${DRY:-0}" = "1" ]; then
    echo "P11B-DRY k8_server=$SERVER_K8"
    md5sum "$SERVER_K8" 2>/dev/null | awk '{print "P11B-DRY k8_md5", $1}'
    [ "$(md5sum "$SERVER_K8" 2>/dev/null | cut -d' ' -f1)" = "$STAMPED_MD5" ] && echo "P11B-DRY md5 MATCHES the stamped build" || echo "P11B-DRY md5 DIFFERS from the stamped build (stated; the offload gate + the [cap]/per-op counts are the functional discriminators)"
    md5sum "$M" 2>/dev/null | awk '{print "P11B-DRY gguf_md5", $1}'
    sha256sum "$PROMPT" 2>/dev/null | cut -c1-16 | awk '{print "P11B-DRY prompt_sha", $1}'
    echo "P11B-DRY a: GGML_PERF_SYNC8=1 GGML_CUDA_DISABLE_GRAPHS=1 $SERVER_K8 -m $M -ngl 99 -t 8 --port 59997 -v (then R1 max_tokens=1, R2 max_tokens=256 - the K=8 sensitivity arm, the 8-op chunk walls)"
    echo "P11B-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi

[ -x "$SERVER_K8" ] || { echo "P11B-ABORT the K=8 build did not land"; exit 1; }
[ -f "$M" ] || { echo "P11B-ABORT model missing"; exit 1; }
[ -f "$PROMPT" ] || { echo "P11B-ABORT prompt missing"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P11B-ABORT $OUT exists and is non-empty (FRESH=1 to reuse)"
    exit 1
fi
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P11B-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$M" | awk '{print "P11B-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "P11B-PROMPT-SHA", $1}'
K8MD5=$(md5sum "$SERVER_K8" | cut -d' ' -f1)
echo "P11B-K8-MD5 $K8MD5 (stamped $STAMPED_MD5)"
[ "$K8MD5" = "$STAMPED_MD5" ] && echo "P11B-MD5-GATE MATCHES the stamped build" || echo "P11B-MD5-GATE DIFFERS (stated; the functional gates below decide)"

LOG="$OUT/k8b_server.log"
echo "P11B-RUN-CMD k8b: GGML_PERF_SYNC8=1 GGML_CUDA_DISABLE_GRAPHS=1 $SERVER_K8 -m $M -ngl 99 -t 8 --port 59997 -v (then R1 max_tokens=1, R2 max_tokens=256 - the K=8 sensitivity arm)"
env GGML_PERF_SYNC8=1 GGML_CUDA_DISABLE_GRAPHS=1 timeout 900 "$SERVER_K8" -m "$M" -ngl 99 -t 8 --port 59997 -v > "$LOG" 2>&1 &
spid=$!
ready=0
for i in $(seq 1 90); do
    grep -q "listening on" "$LOG" 2>/dev/null && { ready=1; break; }
    kill -0 $spid 2>/dev/null || break
    sleep 2
done
if [ "$ready" != "1" ]; then
    echo "P11B-ABORT the server did not become ready (no listening line; the log is $LOG)"
    kill $spid 2>/dev/null; wait $spid 2>/dev/null
    exit 1
fi
python3 - "$OUT" "$PROMPT" 59997 k8b <<'PYEOF'
import json, sys, urllib.request
out, prompt_path, port, tag = sys.argv[1:5]
prompt = open(prompt_path).read()
def req(max_tokens, label):
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "stream": False,
                      "ignore_eos": True, "temperature": 0}).encode()
    r = urllib.request.urlopen("http://127.0.0.1:%s/completions" % port, data=body, timeout=900)
    d = json.loads(r.read())
    t = d.get("timings", {})
    print("P11B-%s %s prompt_n=%s prompt_ms=%s predicted_n=%s predicted_ms=%s cache_n=%s" % (
        tag, label, t.get("prompt_n"), t.get("prompt_ms"), t.get("predicted_n"),
        t.get("predicted_ms"), t.get("cache_n")), flush=True)
    return t
r1 = req(1, "R1 (the warm prefill - establishes the slot + the KV)")
r2 = req(256, "R2 (the decode step - the slot's native context reuse, the S0 finding)")
open(out + "/k8b_walls.json", "w").write(json.dumps(
    {"R1_warm_prefill_ms": r1.get("prompt_ms"), "R1_cache_n": r1.get("cache_n"),
     "R2_decode_step_prompt_ms": r2.get("prompt_ms"), "R2_predicted_ms": r2.get("predicted_ms"),
     "R2_cache_n": r2.get("cache_n"), "R2_predicted_n": r2.get("predicted_n")}, indent=1))
PYEOF
rcs=$?
kill $spid 2>/dev/null; wait $spid 2>/dev/null
echo "P11B-RUN-RC k8b rc=$rcs"
off=$(grep -c "offloaded 33/33 layers to GPU" "$LOG")
if [ "$off" -ge 1 ]; then
    echo "P11B-GATE1 k8b: offload line present ($off)"
else
    echo "P11B-GATE1-FAIL k8b: the offload line is MISSING - the run does not count (the CPU-build lesson)"
fi
cap=$(grep -c "\[cap\]" "$LOG")
nops=$(grep -c "ggml-perf-sync8\]" "$LOG")
echo "P11B-GATE2 k8b: [cap] lines = $cap, per-op lines = $nops"
[ "$cap" -eq 0 ] && [ "$nops" -gt 1000 ] && echo "P11B-GATE2 k8b: graphs OFF verified (0 [cap] lines, the full per-op path)" || echo "P11B-GATE2-FAIL k8b: graphs did NOT turn off - the run does not count, stated"

python3 - "$OUT" "$BANKED_UNPATCHED_WALL_MS" "$BANKED_K1_COST_MS" <<'PYEOF'
import json, os, re, sys
out, banked_unpatched, banked_k1_cost = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
FLOOR = 18.2  # us/op (P10 measured: 1091.10 ms / 60030 ops)
P10A1 = {
    "MUL_MAT": (2345.25, 17150), "FLASH_ATTN_EXT": (314.40, 8256),
    "SET_ROWS": (189.31, 8256), "ROPE": (183.18, 8256),
    "GLU": (175.34, 8255), "SCALE": (172.33, 8256),
    "GET_ROWS": (10.68, 514), "ADD": (10.19, 381),
}
t = json.load(open(os.path.join(out, "k8b_walls.json")))
r2w = (t.get("R2_decode_step_prompt_ms") or 0) + (t.get("R2_predicted_ms") or 0)
print("P11B-WALL k8b: R2=%.2f ms (%.2f ms/step over 256), decode %.2f tok/s, instrument_cost=%+.2f ms (vs the banked unpatched %.2f)" % (
    r2w, r2w / 256.0, (t.get("R2_predicted_n") or 0) / (t.get("R2_predicted_ms") or 1) * 1000.0,
    r2w - banked_unpatched, banked_unpatched))
print("P11B-COST-DROP (i): K=8 instrument cost = %.2f ms vs K=1 banked %.2f ms = %.2fx drop (the pre-registered expectation: ~8x, the cost is per-sync)" % (
    r2w - banked_unpatched, banked_k1_cost, banked_k1_cost / (r2w - banked_unpatched) if r2w - banked_unpatched else 0.0))
logp = os.path.join(out, "k8b_server.log")
lines = open(logp, errors="replace").read().splitlines()
b, seen = None, 0
for i, ln in enumerate(lines):
    if "launch_slot" in ln:
        seen += 1
        if seen == 2:
            b = i
            break
ops, cap = {}, 0
for ln in lines[b:] if b is not None else []:
    m = re.match(r"\[ggml-perf-sync8\] (\S+) ([0-9.]+)( \[cap\])?", ln)
    if m:
        k = m.group(1)
        ops[k] = ops.get(k, [0.0, 0])
        ops[k][0] += float(m.group(2))
        ops[k][1] += 1
        if m.group(3):
            cap += 1
n_seen = sum(v[1] for v in ops.values())
tot = sum(v[0] for v in ops.values())
print("P11B-DECODE-STEP-PEROP k8b (n_op_lines=%d, the [cap] class = %d lines; R2 wall=%.2f ms):" % (n_seen, cap, r2w))
for k, (ms, cnt) in sorted(ops.items(), key=lambda kv: -kv[1][0]):
    print("  %-16s %10.2f ms  %6.2f%% of op-sum  n=%d" % (k, ms, ms / tot * 100.0 if tot else 0.0, cnt))
# the ops-seen vs ops-expected arithmetic (the standing control)
ops_per_step = n_seen / 256.0 if n_seen else 0.0
print("P11B-OPS-ARITHMETIC: n_layer=32; ops_expected = 32 x 7.1 + 3.5 = 232 per step (the P10 data-derived class); ops_seen = %d lines / 256 steps = %.1f per step; op coverage = %.1f%% (vs the 232 data-derived expected)" % (
    n_seen, ops_per_step, ops_per_step / 232.0 * 100.0 if ops_per_step else 0.0))
# the coverage + remainder (always printed)
cov = tot / r2w * 100.0 if r2w and tot else 0.0
print("P11B-COVERAGE k8b: %.2f%% - remainder %.2f ms (always printed; the K=8 arm is the cost measurement, not the partition - the pre-registered read (b): the aggregate per-op sum should account for ~94%% of the un-instrumented wall %.2f ms, i.e. the sum ~%.2f ms)" % (
    cov, r2w - tot, banked_unpatched, banked_unpatched * 0.94))
# pre-registered (b): the aggregate sum vs ~94% of the un-instrumented wall
target = banked_unpatched * 0.94
if abs(tot - target) / target < 0.10:
    print("P11B-DECISION (b): LANDS (the aggregate per-op sum %.2f ms is within 10%% of the ~94%% target %.2f ms - with the reduced floor the aggregate accounts for the wall)" % (tot, target))
else:
    print("P11B-DECISION (b): OVERSHOOTS/UNDERSHOOTS (the aggregate per-op sum %.2f ms vs the ~94%% target %.2f ms = %+.2f%% - the floor arithmetic is wrong and the serialized column wins)" % (tot, target, (tot - target) / target * 100.0))
# the floor-corrected shares (the K=8 floor per op = 18.2/8 us = 2.275 us,
# the chunk floor 18.2 us / 8 ops; the assumption named: the uniform
# per-op floor)
floor_us = FLOOR / 8.0
tot_c = tot - n_seen * floor_us / 1000.0
print("P11B-FLOOR-CORRECTED k8b (the per-op floor %.3f us; the corrected shares, the assumption: the uniform per-op floor):" % floor_us)
for k, (ms, cnt) in sorted(ops.items(), key=lambda kv: -(kv[1][0] - kv[1][1] * floor_us / 1000.0)):
    print("  %-16s %6.2f%%" % (k, (ms - cnt * floor_us / 1000.0) / tot_c * 100.0 if tot_c > 0 else 0.0))
# the K=1 P10 a1 floor-corrected for the side-by-side
p10a1_toc = sum(ms - n * FLOOR / 1000.0 for ms, n in P10A1.values())
print("P11B-FLOOR-CORRECTED K=1 P10a1 (the per-op floor %.1f us; the side-by-side reference):" % FLOOR)
for k, (ms, n) in P10A1.items():
    print("  %-16s %6.2f%%" % (k, (ms - n * FLOOR / 1000.0) / p10a1_toc * 100.0 if p10a1_toc > 0 else 0.0))
PYEOF
rc=$?
echo "P11B-DONE $(date -u +%H:%M:%S) rc=$rc"
echo "P11B-RESULT-FILES $(find "$OUT" -type f | wc -l)"
