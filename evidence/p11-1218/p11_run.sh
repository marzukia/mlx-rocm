#!/bin/bash
# P11 (cloudy P10 ruling, the floor-sensitivity arm + the repeat arm,
# ~2 min of card): 4 runs, one directory per attempt.
# Arm (a) SENSITIVITY: the K=8 sync build (9ad28c3, build-rocm-p11b) +
#   GGML_PERF_SYNC8=1 + GGML_CUDA_DISABLE_GRAPHS=1, 2 runs. Only every
#   8th op syncs; the per-op line's wall = the 8-op chunk wall on the
#   sync position, ~the enqueue on the other 7.
# Arm (b) REPEAT: the P10 a1 run (build-rocm-perf2, md5 1be67146) +
#   GGML_PERF_SYNC=1 + GGML_CUDA_DISABLE_GRAPHS=1, 2 runs.
# The per-class spread (the max-min)/mean across the 2 runs (arm (b)
#   vs the P10 a1 banked; arm (a) vs its own K=8 repeat) for the
#   record.
# PRE-REGISTERED (written before any number exists):
#   (i) the K=8 instrument cost (R2 wall - the banked unpatched
#       2358.24) should fall ~8x vs the K=1 (1091.10, P10 a1) - the
#       cost is per-sync.
#   (ii) the floor-corrected shares at K=1 (P10 a1) vs K=8 (the chunk
#       share / 8; the K=8 floor per op = 18.2/8 us, the chunk floor
#       18.2 us / 8 ops): agreement (within a few points) -> the floor
#       model is robust; divergence -> the small-class shares are a
#       floor artifact (a named failure; the serialized column wins).
# GATES: the offload line in every run; the graphs-off verification
# (the [cap] count = 0, the per-op line count, the discriminator class);
# the wall printed before any table; the two-sided coverage band
# (the K=1 arm: 85-100% expect, the P10 a1 class); the remainder
# ALWAYS printed.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p11}
OUT=${OUT-$BASE/a$ATTEMPT}
SERVER_K8=${SERVER_K8-$HOME/llama.cpp/build-rocm-p11b/bin/llama-server}
SERVER_K1=${SERVER_K1-$HOME/llama.cpp/build-rocm-perf2/bin/llama-server}
M=${M-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}
BANKED_UNPATCHED_WALL_MS=${BANKED_UNPATCHED_WALL_MS-2358.24}
BANKED_K1_COST_MS=${BANKED_K1_COST_MS-1091.10}

if [ "${DRY:-0}" = "1" ]; then
    echo "P11-DRY k8_server=$SERVER_K8"
    echo "P11-DRY k1_server=$SERVER_K1"
    echo "P11-DRY model=$M"
    echo "P11-DRY prompt=$PROMPT"
    echo "P11-DRY out=$OUT (attempt $ATTEMPT)"
    echo "P11-DRY banked_unpatched_wall_ms=$BANKED_UNPATCHED_WALL_MS (P10 a1, the third point, not re-run)"
    echo "P11-DRY banked_k1_cost_ms=$BANKED_K1_COST_MS (P10 a1, not re-run)"
    md5sum "$M" 2>/dev/null | awk '{print "P11-DRY gguf_md5", $1}'
    sha256sum "$PROMPT" 2>/dev/null | cut -c1-16 | awk '{print "P11-DRY prompt_sha", $1}'
    md5sum "$SERVER_K8" 2>/dev/null | awk '{print "P11-DRY k8_md5", $1}'
    md5sum "$SERVER_K1" 2>/dev/null | awk '{print "P11-DRY k1_md5", $1}'
    echo "P11-DRY a1/a2: GGML_PERF_SYNC8=1 GGML_CUDA_DISABLE_GRAPHS=1 $SERVER_K8 -m $M -ngl 99 -t 8 --port 59997/59998 -v (then R1 max_tokens=1, R2 max_tokens=256 - the K=8 sensitivity arm, the 8-op chunk walls)"
    echo "P11-DRY b1/b2: GGML_PERF_SYNC=1 GGML_CUDA_DISABLE_GRAPHS=1 $SERVER_K1 -m $M -ngl 99 -t 8 --port 59999/60000 -v (then R1 max_tokens=1, R2 max_tokens=256 - the P10 a1 repeat)"
    echo "P11-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi

# wait for the K=8 build (the build runs in parallel; the wait is not
# card time)
for i in $(seq 1 150); do
    [ -x "$SERVER_K8" ] && break
    sleep 5
done
[ -x "$SERVER_K8" ] || { echo "P11-ABORT the K=8 build did not land (build-rocm-p11b/bin/llama-server missing after 12.5 min)"; exit 1; }
[ -x "$SERVER_K1" ] || { echo "P11-ABORT the K=1 server missing"; exit 1; }
[ -f "$M" ] || { echo "P11-ABORT model missing"; exit 1; }
[ -f "$PROMPT" ] || { echo "P11-ABORT prompt missing"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P11-ABORT $OUT exists and is non-empty (the clobber rule: FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P11-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$M" | awk '{print "P11-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "P11-PROMPT-SHA", $1}'
md5sum "$SERVER_K8" | awk '{print "P11-K8-MD5", $1}'
md5sum "$SERVER_K1" | awk '{print "P11-K1-MD5", $1}'

vehicle() {
    # $1 = tag, $2 = server bin, $3 = port, $4 = env (space-separated)
    local tag="$1" bin="$2" port="$3" env="$4"
    local log="$OUT/${tag}_server.log"
    local cmd="$bin -m $M -ngl 99 -t 8 --port $port -v"
    echo "P11-RUN-CMD $tag: $env $cmd (then R1 max_tokens=1, R2 max_tokens=256 - the decode-only protocol)"
    env $env timeout 900 "$bin" -m "$M" -ngl 99 -t 8 --port "$port" -v > "$log" 2>&1 &
    local spid=$!
    local ready=0
    for i in $(seq 1 90); do
        grep -q "listening on" "$log" 2>/dev/null && { ready=1; break; }
        kill -0 $spid 2>/dev/null || break
        sleep 2
    done
    if [ "$ready" != "1" ]; then
        echo "P11-ABORT $tag: the server did not become ready (no listening line; the log is $log)"
        kill $spid 2>/dev/null; wait $spid 2>/dev/null
        return 1
    fi
    python3 - "$OUT" "$PROMPT" "$port" "$tag" <<'PYEOF'
import json, sys, urllib.request
out, prompt_path, port, tag = sys.argv[1:5]
prompt = open(prompt_path).read()
def req(max_tokens, label):
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "stream": False,
                      "ignore_eos": True, "temperature": 0}).encode()
    r = urllib.request.urlopen("http://127.0.0.1:%s/completions" % port, data=body, timeout=900)
    d = json.loads(r.read())
    t = d.get("timings", {})
    print("P11-%s %s prompt_n=%s prompt_ms=%s predicted_n=%s predicted_ms=%s cache_n=%s" % (
        tag, label, t.get("prompt_n"), t.get("prompt_ms"), t.get("predicted_n"),
        t.get("predicted_ms"), t.get("cache_n")), flush=True)
    return t
r1 = req(1, "R1 (the warm prefill - establishes the slot + the KV)")
r2 = req(256, "R2 (the decode step - the slot's native context reuse, the S0 finding)")
open(out + "/%s_walls.json" % tag, "w").write(json.dumps(
    {"R1_warm_prefill_ms": r1.get("prompt_ms"), "R1_cache_n": r1.get("cache_n"),
     "R2_decode_step_prompt_ms": r2.get("prompt_ms"), "R2_predicted_ms": r2.get("predicted_ms"),
     "R2_cache_n": r2.get("cache_n"), "R2_predicted_n": r2.get("predicted_n")}, indent=1))
PYEOF
    local rcs=$?
    kill $spid 2>/dev/null; wait $spid 2>/dev/null
    echo "P11-RUN-RC $tag rc=$rcs"
    local off
    off=$(grep -c "offloaded 33/33 layers to GPU" "$log")
    if [ "$off" -ge 1 ]; then
        echo "P11-GATE1 $tag: offload line present ($off)"
    else
        echo "P11-GATE1-FAIL $tag: the offload line is MISSING - the run does not count (the CPU-build lesson)"
    fi
    local cap nops
    cap=$(grep -c "\[cap\]" "$log")
    case "$tag" in
        k8*) nops=$(grep -c "ggml-perf-sync8\]" "$log") ;;
        *) nops=$(grep -c "ggml-perf-sync\]" "$log") ;;
    esac
    if [ "$cap" -eq 0 ] && [ "$nops" -gt 1000 ]; then
        echo "P11-GATE2 $tag: graphs OFF verified ([cap] lines = 0, per-op lines = $nops)"
    else
        echo "P11-GATE2-FAIL $tag: graphs did NOT turn off ($cap [cap] lines, $nops per-op lines) - the run does not count, stated"
    fi
    return 0
}

vehicle k8a1 "$SERVER_K8" 59997 "GGML_PERF_SYNC8=1 GGML_CUDA_DISABLE_GRAPHS=1"
vehicle k8a2 "$SERVER_K8" 59998 "GGML_PERF_SYNC8=1 GGML_CUDA_DISABLE_GRAPHS=1"
vehicle k1b1 "$SERVER_K1" 59999 "GGML_PERF_SYNC=1 GGML_CUDA_DISABLE_GRAPHS=1"
vehicle k1b2 "$SERVER_K1" 60000 "GGML_PERF_SYNC=1 GGML_CUDA_DISABLE_GRAPHS=1"

# the read: the walls before any table, the per-op tables for both
# arms (the serialized column + the floor-corrected column, the
# assumption named), the per-class spread, the pre-registered reads
# applied by name, the coverage band, the remainder always printed.
python3 - "$OUT" "$BANKED_UNPATCHED_WALL_MS" "$BANKED_K1_COST_MS" <<'PYEOF'
import json, os, re, sys
out, banked_unpatched, banked_k1_cost = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
FLOOR = 18.2  # us/op (P10 measured: 1091.10 ms / 60030 ops)
# P10 a1 banked per-class (wall ms, n) - the third point, not re-run
P10A1 = {
    "MUL_MAT": (2345.25, 17150), "FLASH_ATTN_EXT": (314.40, 8256),
    "SET_ROWS": (189.31, 8256), "ROPE": (183.18, 8256),
    "GLU": (175.34, 8255), "SCALE": (172.33, 8256),
    "GET_ROWS": (10.68, 514), "ADD": (10.19, 381),
}
P10A1_WALL = 3449.34

def load(tag):
    p = os.path.join(out, "%s_walls.json" % tag)
    return json.load(open(p)) if os.path.exists(p) else {}

def r2wall(t):
    return (t.get("R2_decode_step_prompt_ms") or 0) + (t.get("R2_predicted_ms") or 0)

def parse(tag, pattern):
    logp = os.path.join(out, "%s_server.log" % tag)
    if not os.path.exists(logp):
        return None
    lines = open(logp, errors="replace").read().splitlines()
    b, seen = None, 0
    for i, ln in enumerate(lines):
        if "launch_slot" in ln:
            seen += 1
            if seen == 2:
                b = i
                break
    if b is None:
        return None
    ops, cap = {}, 0
    for ln in lines[b:]:
        m = re.match(pattern, ln)
        if m:
            k = m.group(1)
            ops[k] = ops.get(k, [0.0, 0])
            ops[k][0] += float(m.group(2))
            ops[k][1] += 1
            if m.group(3):
                cap += 1
    return {"ops": ops, "cap": cap}

def corrected_shares(ops, floor_us):
    # the floor-corrected column: per-class corrected wall = wall - n x floor;
    # the share = corrected class / corrected total (the assumption named:
    # the uniform per-op floor)
    tot_c = sum(ms - n * floor_us / 1000.0 for ms, n in ops.values())
    sh = {}
    for k, (ms, n) in ops.items():
        sh[k] = (ms - n * floor_us / 1000.0) / tot_c * 100.0 if tot_c > 0 else 0.0
    return sh

print("=" * 60)
print("P11-DECODE-STEP (graphs OFF; R2: the warm prefill is outside the timed region - the slot's native context reuse, the S0 finding; the R2 prefill is the cache-hit class, stated)")

# the walls side by side (BEFORE any per-op number)
walls = {t: load(t) for t in ("k8a1", "k8a2", "k1b1", "k1b2")}
for tag in ("k8a1", "k8a2", "k1b1", "k1b2"):
    t = walls.get(tag, {})
    if t.get("R2_predicted_ms"):
        w = r2wall(t)
        print("P11-WALL %s: R2=%.2f ms (%.2f ms/step over 256), decode %.2f tok/s, instrument_cost=%+.2f ms (vs the banked unpatched %.2f)" % (
            tag, w, w / 256.0, (t.get("R2_predicted_n") or 0) / (t.get("R2_predicted_ms") or 1) * 1000.0,
            w - banked_unpatched, banked_unpatched))

# pre-registered (i): the K=8 instrument cost vs the K=1 (banked 1091.10)
k8_costs = [r2wall(t) - banked_unpatched for t in ("k8a1", "k8a2") if t in walls and walls[t].get("R2_predicted_ms")]
if k8_costs:
    k8c = sum(k8_costs) / len(k8_costs)
    print("P11-COST-DROP (i): K=8 instrument cost = %.2f ms (the mean of %d runs) vs K=1 banked %.2f ms = %.2fx drop (the pre-registered expectation: ~8x, the cost is per-sync)" % (
        k8c, len(k8_costs), banked_k1_cost, banked_k1_cost / k8c if k8c else 0.0))

# the per-op tables for both arms (the serialized column + the
# floor-corrected column, the assumption named: the uniform per-op
# floor; the K=8 floor per op = 18.2/8 us, the chunk floor 18.2 us /
# 8 ops)
def table(tag, pattern, floor_us):
    d = parse(tag, pattern)
    if d is None:
        print("P11-PEROP %s NOT-COMPUTED (the log or the R2 boundary is missing; the run does not count)" % tag)
        return
    ops, cap = d["ops"], d["cap"]
    n_seen = sum(v[1] for v in ops.values())
    tot = sum(v[0] for v in ops.values())
    t = walls.get(tag, {})
    w = r2wall(t)
    print("P11-DECODE-STEP-PEROP %s (n_op_lines=%d, the [cap] class = %d lines; R2 wall=%.2f ms):" % (tag, n_seen, cap, w))
    for k, (ms, cnt) in sorted(ops.items(), key=lambda kv: -kv[1][0]):
        print("  %-16s %10.2f ms  %6.2f%% of op-sum  %6.2f%% of R2 wall  n=%d" % (
            k, ms, ms / tot * 100.0 if tot else 0.0, ms / w * 100.0 if w else 0.0, cnt))
    # the floor-corrected column (the assumption named: the uniform
    # per-op floor; the arithmetic: per-op wall - floor, the share =
    # the corrected class / the corrected total)
    sh = corrected_shares(ops, floor_us)
    print("P11-FLOOR-CORRECTED %s (the per-op floor %.3f us, the assumption: the uniform per-op floor; the corrected shares):" % (tag, floor_us))
    for k in sorted(sh, key=lambda x: -sh[x]):
        print("  %-16s %6.2f%%" % (k, sh[k]))
    # the two-sided band, applied by name
    if w and tot:
        cov = tot / w * 100.0
        rem = w - tot
        if cov > 100.0:
            verdict = "SHAPE-ONLY (> 100% = overlap - the per-op sum exceeds the wall; never as a partition)"
        elif abs(cov - 100.0) < 0.05:
            verdict = "VOID (100% exactly = the sync did not serialize - the patch defect)"
        elif cov >= 85.0:
            verdict = "PARTITION (85-100% = the per-op sum accounts for the wall)"
        else:
            verdict = "VOID (< 85% = unaccounted GPU work remains)"
        print("P11-COVERAGE %s: %.2f%% (%s) - remainder %.2f ms (always printed)" % (tag, cov, verdict, rem))
    else:
        print("P11-COVERAGE %s: NOT-COMPUTED (no per-op sum or wall)" % tag)
    return ops

ops_k8a1 = table("k8a1", r"\[ggml-perf-sync8\] (\S+) ([0-9.]+)( \[cap\])?", FLOOR / 8.0)
ops_k8a2 = table("k8a2", r"\[ggml-perf-sync8\] (\S+) ([0-9.]+)( \[cap\])?", FLOOR / 8.0)
ops_k1b1 = table("k1b1", r"\[ggml-perf-sync\] (\S+) ([0-9.]+)( \[cap\])?", FLOOR)
ops_k1b2 = table("k1b2", r"\[ggml-perf-sync\] (\S+) ([0-9.]+)( \[cap\])?", FLOOR)

# the per-class spread (the max-min)/mean across the runs
def spread(tags_ops):
    # tags_ops = [(tag, ops)] with the P10 a1 banked as a point
    res = {}
    keys = set()
    for _, o in tags_ops:
        if o:
            keys.update(o.keys())
    for k in sorted(keys):
        vals = [o[k][0] for _, o in tags_ops if o and k in o]
        if len(vals) >= 2:
            res[k] = (max(vals) - min(vals)) / (sum(vals) / len(vals)) * 100.0
    return res

k1_points = [("P10a1", P10A1)] + [(t, o) for t, o in (("k1b1", ops_k1b1), ("k1b2", ops_k1b2)) if o]
print("P11-SPREAD k1 (the P10 a1 banked + the 2 repeat runs, the per-class wall, the (max-min)/mean):")
for k, v in spread(k1_points).items():
    print("  %-16s %6.2f%%" % (k, v))
k8_points = [("k8a1", ops_k8a1), ("k8a2", ops_k8a2)]
print("P11-SPREAD k8 (the 2 K=8 runs, the per-class wall, the (max-min)/mean):")
for k, v in spread(k8_points).items():
    print("  %-16s %6.2f%%" % (k, v))

# pre-registered (ii): the floor-corrected shares at K=1 (P10 a1) vs
# K=8 (the chunk share / 8)
sh_k1 = corrected_shares(P10A1, FLOOR)
sh_k8 = corrected_shares(ops_k8a1 or {}, FLOOR / 8.0) if ops_k8a1 else {}
sh_k8b = corrected_shares(ops_k8a2 or {}, FLOOR / 8.0) if ops_k8a2 else {}
print("P11-PRE-REGISTERED (ii) the floor-corrected shares (the K=1 P10 a1 banked vs the K=8 arm, the chunk share / 8, the floor per op 18.2 us (K=1) vs 2.275 us (K=8)):")
print("  %-16s %8s %8s %8s %8s" % ("class", "K1_P10a1", "K8a1", "K8a2", "max_delta"))
rows = []
for k in sorted(set(list(sh_k1) + list(sh_k8) + list(sh_k8b)), key=lambda x: -sh_k1.get(x, 0.0)):
    d1 = abs(sh_k8.get(k, 0.0) - sh_k1.get(k, 0.0)) if k in sh_k1 else 0.0
    d2 = abs(sh_k8b.get(k, 0.0) - sh_k1.get(k, 0.0)) if k in sh_k1 else 0.0
    rows.append((k, sh_k1.get(k, 0.0), sh_k8.get(k, 0.0), sh_k8b.get(k, 0.0), max(d1, d2)))
    print("  %-16s %8.2f %8.2f %8.2f %8.2f" % (k, sh_k1.get(k, 0.0), sh_k8.get(k, 0.0), sh_k8b.get(k, 0.0), max(d1, d2)))
if rows:
    mx = max(r[4] for r in rows)
    if mx <= 3.0:
        print("P11-DECISION (ii): AGREE (the max floor-corrected delta %.2f points <= 3 - the floor model is ROBUST; the floor-corrected shares stand)" % mx)
    else:
        print("P11-DECISION (ii): DIVERGE (the max floor-corrected delta %.2f points > 3 - the small-class shares are a floor artifact, a named failure; the serialized column wins)" % mx)
else:
    print("P11-DECISION (ii): NOT-COMPUTED (the K=8 tables are missing)")
print("=" * 60)
PYEOF
rc=$?
echo "P11-READ-RC rc=$rc"
echo "P11-DONE $(date -u +%H:%M:%S) rc=$rc"
echo "P11-RESULT-FILES $(find "$OUT" -type f | wc -l)"
