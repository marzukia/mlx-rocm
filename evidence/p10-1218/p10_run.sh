#!/bin/bash
# P10 (cloudy 12-18 P9 ruling, the per-op shape with graphs OFF, the
# route never tried - one flag: GGML_CUDA_DISABLE_GRAPHS, graph.cuh:66):
# 2 runs, ~20 s of card. THE RUNS (same gguf/prompt, the decode form,
# one directory per attempt, DRY first with the resolved command lines,
# the offload line gating every run, session START/DONE, no status
# lines while it runs):
#   (a) the sync build (build-rocm-perf2, 1be67146) with
#       GGML_PERF_SYNC=1 + GGML_CUDA_DISABLE_GRAPHS=1 - the per-op
#       table (the route never tried)
#   (b) the unpatched vehicle (build-rocm, 3c1f5c63) with
#       GGML_CUDA_DISABLE_GRAPHS=1 - the level pair + the graph-cost
#       measurement
#   (c) the banked graphs-on numbers (2309.88 ms unpatched /
#       111.32 tok/s) as the third point - not re-run.
# THE DECODE-ONLY PROTOCOL (the P9 class): ONE server process per run,
# R1 max_tokens=1 (the warm prefill - outside the timed region),
# R2 max_tokens=256 (the decode step - the slot's native context
# reuse, the S0 finding).
# PRE-REGISTERED READS (written before any number exists):
#   (i) if (a)'s time coverage lands 85-100% AND its
#       ops-seen/ops-expected lands above 90%, the table is the
#       reference's NON-GRAPH decode shape (context, never a board
#       figure, never a percentage of the anchor) and we compare
#       class shares against our own W3 split (GEMM 39.7 / attention
#       8.5 / rest 51.6%);
#   (ii) if (a)'s coverage lands < 85% again, the per-op route is
#       CLOSED ON EVIDENCE (the op counts printed as the proof) and
#       the tooling gap goes to the operator (the three routes + the
#       op-count proof);
#   (iii) if (b) is more than 5% slower than the banked graphs-on
#       wall (2309.88 ms), graph capture is a NAMED LEVER for our
#       decode leg (a large slice of the 4.75 ms we must remove) -
#       the follow-up is a code read, not a measurement.
# THE NEW STANDING CONTROL (the P9 ruling): OPS SEEN vs OPS EXPECTED
# (expected derived from n_layer and the op classes, shown as
# arithmetic) next to the time coverage. n_layer = 32 (the phi4
# config); the per-layer op class (the non-graph forward): MUL_MAT
# 3-4 + FLASH_ATTN_EXT 1 + GLU 1 + ROPE 1 + ADD 1 + SET_ROWS 1 +
# SCALE 1 = 9-10 per layer; ops_expected = 32 x (9..10) + 4 (the
# embedding/lm_head class) = 292..324 per step. ops_seen = the R2
# line count / 256 steps.
# GATES: the offload line in every run; the graphs-off verification
# (the graph_reserve line count = 0 in both logs, stated); the
# two-sided coverage band (85-100% partition, > 100% overlap shape
# only, 100% exactly patch defect VOID, < 85% unaccounted work
# VOID); the remainder ALWAYS printed.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p10}
OUT=${OUT-$BASE/a$ATTEMPT}
SERVER_U=${SERVER_U-$HOME/llama.cpp/build-rocm/bin/llama-server}
SERVER_S=${SERVER_S-$HOME/llama.cpp/build-rocm-perf2/bin/llama-server}
M=${M-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}
BANKED_GRAPHSON_WALL_MS=${BANKED_GRAPHSON_WALL_MS-2309.88}

# DRY=1: the resolved command lines + the digests (side-effect-free).
if [ "${DRY:-0}" = "1" ]; then
    echo "P10-DRY unpatched_server=$SERVER_U"
    echo "P10-DRY sync_server=$SERVER_S"
    echo "P10-DRY model=$M"
    echo "P10-DRY prompt=$PROMPT"
    echo "P10-DRY out=$OUT (attempt $ATTEMPT)"
    echo "P10-DRY banked_graphson_wall_ms=$BANKED_GRAPHSON_WALL_MS (the third point, not re-run)"
    md5sum "$M" 2>/dev/null | awk '{print "P10-DRY gguf_md5", $1}'
    sha256sum "$PROMPT" 2>/dev/null | cut -c1-16 | awk '{print "P10-DRY prompt_sha", $1}'
    md5sum "$SERVER_U" 2>/dev/null | awk '{print "P10-DRY unpatched_md5", $1}'
    md5sum "$SERVER_S" 2>/dev/null | awk '{print "P10-DRY sync_md5", $1}'
    echo "P10-DRY a: GGML_PERF_SYNC=1 GGML_CUDA_DISABLE_GRAPHS=1 $SERVER_S -m $M -ngl 99 -t 8 --port 59995 -v (then R1 max_tokens=1, R2 max_tokens=256 - the decode step, graphs OFF, the per-op-sync lines after the R2 boundary)"
    echo "P10-DRY b: GGML_CUDA_DISABLE_GRAPHS=1 $SERVER_U -m $M -ngl 99 -t 8 --port 59996 -v (then R1 max_tokens=1, R2 max_tokens=256 - the level pair, graphs OFF, the graph-cost measurement)"
    echo "P10-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi

[ -x "$SERVER_U" ] || { echo "P10-ABORT unpatched server missing"; exit 1; }
[ -x "$SERVER_S" ] || { echo "P10-ABORT sync server missing"; exit 1; }
[ -f "$M" ] || { echo "P10-ABORT model missing"; exit 1; }
[ -f "$PROMPT" ] || { echo "P10-ABORT prompt missing"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P10-ABORT $OUT exists and is non-empty (the clobber rule: one output dir per attempt - FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P10-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$M" | awk '{print "P10-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "P10-PROMPT-SHA", $1}'
md5sum "$SERVER_U" | awk '{print "P10-UNPATCHED-MD5", $1}'
md5sum "$SERVER_S" | awk '{print "P10-SYNC-MD5", $1}'

vehicle() {
    # $1 = tag, $2 = server bin, $3 = port, $4 = env (space-separated)
    local tag="$1" bin="$2" port="$3" env="$4"
    local log="$OUT/${tag}_server.log"
    local cmd="$bin -m $M -ngl 99 -t 8 --port $port -v"
    if [ -n "$env" ]; then cmd="$env $cmd"; fi
    echo "P10-RUN-CMD $tag: $cmd (then R1 max_tokens=1, R2 max_tokens=256 - the decode-only protocol)"
    if [ -n "$env" ]; then
        env $env timeout 900 "$bin" -m "$M" -ngl 99 -t 8 --port "$port" -v > "$log" 2>&1 &
    else
        timeout 900 "$bin" -m "$M" -ngl 99 -t 8 --port "$port" -v > "$log" 2>&1 &
    fi
    local spid=$!
    local ready=0
    for i in $(seq 1 90); do
        grep -q "listening on" "$log" 2>/dev/null && { ready=1; break; }
        kill -0 $spid 2>/dev/null || break
        sleep 2
    done
    if [ "$ready" != "1" ]; then
        echo "P10-ABORT $tag: the server did not become ready (no listening line; the log is $log)"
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
    print("P10-%s %s prompt_n=%s prompt_ms=%s predicted_n=%s predicted_ms=%s cache_n=%s" % (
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
    echo "P10-RUN-RC $tag rc=$rcs"
    # the offload gate (every run)
    local off
    off=$(grep -c "offloaded 33/33 layers to GPU" "$log")
    if [ "$off" -ge 1 ]; then
        echo "P10-GATE1 $tag: offload line present ($off)"
    else
        echo "P10-GATE1-FAIL $tag: the offload line is MISSING - the run does not count (the CPU-build lesson)"
    fi
    # the graphs-off verification (the a1 gate defect on the record:
    # graph_reserve is the CPU-side llama-context allocation - present in
    # EVERY run, not a discriminator: P9 24 / P10 24. The actual
    # graph-off signals: the [cap] line count = 0 (P9: 811) + the
    # per-op line count per step (P9: ~10, the graph-replay class;
    # graphs off: the full per-op path, the 231.7/step class).
    local cap
    cap=$(grep -c "\[cap\]" "$log")
    local nops
    nops=$(grep -c "ggml-perf-sync\]" "$log")
    echo "P10-GATE2 $tag: graph_reserve lines = $(grep -c 'graph_reserve' "$log") (the CPU-side allocation, NOT a discriminator), [cap] lines = $cap, per-op lines = $nops"
    if [ "$cap" -eq 0 ] && [ "$nops" -gt 1000 ]; then
        echo "P10-GATE2 $tag: graphs OFF verified (0 [cap] lines, the full per-op path)"
    else
        echo "P10-GATE2-FAIL $tag: graphs did NOT turn off ($cap [cap] lines, $nops per-op lines) - the run does not count, stated"
    fi
    return 0
}

vehicle sync "$SERVER_S" 59995 "GGML_PERF_SYNC=1 GGML_CUDA_DISABLE_GRAPHS=1"
vehicle unpatched "$SERVER_U" 59996 "GGML_CUDA_DISABLE_GRAPHS=1"

# the read: the wall pair (a vs b, the level pair) + (b vs the banked
# graphs-on wall, the graph cost), the per-op table for the decode
# step (the [ggml-perf-sync] lines after the R2 boundary), the
# two-sided coverage band, the OPS SEEN vs OPS EXPECTED arithmetic
# (the new standing control), the pre-registered reads applied by name
python3 - "$OUT" "$BANKED_GRAPHSON_WALL_MS" <<'PYEOF'
import json, os, re, sys
out, banked_wall = sys.argv[1], float(sys.argv[2])
walls = {}
for tag in ("sync", "unpatched"):
    p = os.path.join(out, "%s_walls.json" % tag)
    if os.path.exists(p):
        walls[tag] = json.load(open(p))

def r2wall(t):
    return (t.get("R2_decode_step_prompt_ms") or 0) + (t.get("R2_predicted_ms") or 0)

print("=" * 60)
print("P10-DECODE-STEP (graphs OFF; R2: the warm prefill is outside the timed region - the slot's native context reuse, the S0 finding; the R2 prefill is the cache-hit class, stated)")
# the walls side by side (BEFORE any per-op number)
if "sync" in walls and "unpatched" in walls:
    s, u = walls["sync"], walls["unpatched"]
    sw, uw = r2wall(s), r2wall(u)
    if sw and uw:
        print("P10-WALL-PAIR (R2, graphs off): unpatched=%.2f ms sync=%.2f ms instrument_cost=%+.2f ms (%+.2f%%)" % (
            uw, sw, sw - uw, (sw - uw) / uw * 100.0))
    # the graph cost: (b) graphs-off vs the banked graphs-on wall
    if uw:
        gc = uw - banked_wall
        print("P10-GRAPH-COST (b graphs-off vs the banked graphs-on wall): graphs_off=%.2f ms graphson_banked=%.2f ms graph_cost=%+.2f ms (%+.2f%% - the pre-registered read (iii) threshold: > +5%% slower = graph capture is a NAMED LEVER)" % (
            uw, banked_wall, gc, gc / banked_wall * 100.0))
    for tag, t in (("unpatched", u), ("sync", s)):
        if t.get("R2_predicted_ms"):
            print("P10-RATES %s: prefill-hit %.2f tok/s (%.2f ms / %s tok), decode %.2f tok/s (%.2f ms / %s tok)" % (
                tag,
                (t.get("R2_cache_n") or 0) / (t.get("R2_decode_step_prompt_ms") or 1) * 1000 if t.get("R2_decode_step_prompt_ms") else 0,
                t.get("R2_decode_step_prompt_ms") or 0, t.get("R2_cache_n"),
                (t.get("R2_predicted_n") or 0) / (t.get("R2_predicted_ms") or 1) * 1000,
                t.get("R2_predicted_ms") or 0, t.get("R2_predicted_n")))
else:
    print("P10-WALL-PAIR MISSING (%s) - the run does not count" % walls.keys())

# the per-op table for the decode step (the sync vehicle's R2 lines)
logp = os.path.join(out, "sync_server.log")
if os.path.exists(logp):
    lines = open(logp, errors="replace").read().splitlines()
    b = None
    seen = 0
    for i, ln in enumerate(lines):
        if "launch_slot" in ln:
            seen += 1
            if seen == 2:
                b = i
                break
    if b is None:
        print("P10-PEROP NOT-COMPUTED (the R2 boundary - the second launch_slot line - was not found; the run does not count)")
    else:
        ops = {}
        cap = 0
        for ln in lines[b:]:
            m = re.match(r"\[ggml-perf-sync\] (\S+) ([0-9.]+)( \[cap\])?", ln)
            if m:
                k = m.group(1)
                ops[k] = ops.get(k, [0.0, 0])
                ops[k][0] += float(m.group(2))
                ops[k][1] += 1
                if m.group(3):
                    cap += 1
        n_seen_total = sum(v[1] for v in ops.values())
        tot = sum(v[0] for v in ops.values())
        s = walls.get("sync", {})
        sw = r2wall(s)
        # the OPS SEEN vs OPS EXPECTED arithmetic (the new standing
        # control, the P9 ruling): n_layer = 32 (the phi4 config); the
        # per-layer op class (the non-graph forward): MUL_MAT 3-4 +
        # FLASH_ATTN_EXT 1 + GLU 1 + ROPE 1 + ADD 1 + SET_ROWS 1 +
        # SCALE 1 = 9-10 per layer; ops_expected = 32 x (9..10) + 4
        # (the embedding/lm_head class) = 292..324 per step.
        ops_per_step = n_seen_total / 256.0 if n_seen_total else 0.0
        exp_lo, exp_hi = 32 * 9 + 4, 32 * 10 + 4
        print("P10-OPS-ARITHMETIC (the new standing control): n_layer=32; per-layer class = MUL_MAT 3-4 + FLASH_ATTN_EXT 1 + GLU 1 + ROPE 1 + ADD 1 + SET_ROWS 1 + SCALE 1 = 9-10; ops_expected = 32 x (9..10) + 4 = %d..%d per step; ops_seen = %d lines / 256 steps = %.1f per step; op coverage = %.1f%% (vs the %d lower bound)" % (
            exp_lo, exp_hi, n_seen_total, ops_per_step,
            ops_per_step / exp_lo * 100.0, exp_lo))
        print("P10-DECODE-STEP-PEROP (n_op_lines=%d, the [cap] class = %d lines, the capture class stated; R2 wall=%.2f ms):" % (
            n_seen_total, cap, sw))
        for k, (ms, cnt) in sorted(ops.items(), key=lambda kv: -kv[1][0]):
            print("  %-16s %10.2f ms  %6.2f%% of op-sum  %6.2f%% of R2 wall  n=%d" % (
                k, ms, ms / tot * 100.0 if tot else 0.0,
                ms / sw * 100.0 if sw else 0.0, cnt))
        # the two-sided band (the P8 ruling), applied by name
        if sw and tot:
            cov = tot / sw * 100.0
            rem = sw - tot
            if cov > 100.0:
                verdict = "SHAPE-ONLY (> 100% = overlap - the per-op sum exceeds the wall; never as a partition)"
            elif abs(cov - 100.0) < 0.05:
                verdict = "VOID (100% exactly = the sync did not serialize - the patch defect)"
            elif cov >= 85.0:
                verdict = "PARTITION (85-100% = the per-op sum accounts for the wall)"
            else:
                verdict = "VOID (< 85% = unaccounted GPU work remains - the per-op route is CLOSED ON EVIDENCE, the op counts the proof, the tooling gap goes to the operator)"
            print("P10-COVERAGE: %.2f%% (%s) - remainder %.2f ms (always printed)" % (cov, verdict, rem))
            # the pre-registered reads (i) + (ii), applied by name
            op_cov = ops_per_step / exp_lo * 100.0
            if cov >= 85.0 and cov <= 100.0 and op_cov > 90.0:
                print("P10-PRE-REGISTERED (i) APPLIES: the table is the reference's NON-GRAPH decode shape (context, never a board figure, never a percentage of the anchor) - the class shares are compared against our W3 split (GEMM 39.7 / attention 8.5 / rest 51.6%) in the terminal read.")
            elif cov < 85.0:
                print("P10-PRE-REGISTERED (ii) APPLIES: coverage < 85% again - the per-op route is CLOSED ON EVIDENCE (the op counts above are the proof); the tooling gap goes to the operator (the three routes + the op-count proof).")
            else:
                print("P10-PRE-REGISTERED (i)/(ii) do not apply: coverage %.2f%%, op coverage %.1f%% - the data is reported (no averaging, no explaining)." % (cov, op_cov))
        else:
            print("P10-COVERAGE: NOT-COMPUTED (no per-op sum or wall)")
else:
    print("P10-PEROP NOT-COMPUTED (the sync server log is missing)")
print("=" * 60)
PYEOF
rc=$?
echo "P10-READ-RC rc=$rc"

# the accumulated idle (the P9 finish 2026-12-18 14:18:44 UTC -> this launch)
python3 - <<'PYEOF'
from datetime import datetime, timezone
launch = datetime.now(timezone.utc)
base = datetime(2026, 12, 18, 14, 18, 44, tzinfo=timezone.utc)
gap = int((launch - base).total_seconds())
print("P10-TERMINAL accumulated-idle from the P9 finish (14:18:44 UTC) to this launch = %d s (%.1f min)" % (gap, gap / 60.0))
PYEOF

# the tree + diff identifier counts (the pattern set via the environment -
# the self-reference class; the ERE form - the BRE dead-guard class corrected)
python3 - <<'PYEOF'
import subprocess, os
repo = os.path.expanduser("~/mlx-rocm")
pats = os.environ.get("P10_SCAN_PATS", "")
if not pats:
    print("P10-TERMINAL tree-identifier-count=NOT-RUN (the pattern set was not provided - the self-reference class; the record carries the operator's scan) diff-identifier-count=NOT-RUN")
else:
    tree = subprocess.run(["bash", "-c",
        "cd %s && git ls-files | xargs grep -cE '%s' 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}'" % (repo, pats)],
        capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["bash", "-c",
        "cd %s && git log --oneline -3 --name-only | grep -E '\\.(py|sh|hip|md)$' | sort -u | xargs -r grep -cE '%s' 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}'" % (repo, pats)],
        capture_output=True, text=True).stdout.strip()
    print("P10-TERMINAL tree-identifier-count=%s (the standing rule: zero at the tip) diff-identifier-count=%s (the p10 commits' content)" % (tree, diff))
PYEOF
echo "P10-DONE $(date -u +%H:%M:%S) rc=$rc"
echo "P10-RESULT-FILES $(find "$OUT" -type f | wc -l)"