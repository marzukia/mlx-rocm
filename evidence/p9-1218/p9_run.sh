#!/bin/bash
# P9 (cloudy 12-18 P9 order + pre-flight, the decode per-op shape, the
# live route): the per-op-sync instrument (GGML_PERF_SYNC, the per-op
# wait form - the per-op device sync serializes the dispatch class; the
# sync is skipped inside a CUDA graph capture, the line is marked [cap],
# the dispatch wall only, the capture class stated). THE VEHICLES: the
# unpatched build-rocm (ed1c14f3, f10ff3b) + the per-op-sync build
# build-rocm-perf2 (the digest stamped; 70ac00b1 stays untouched).
# THE DECODE-ONLY PROTOCOL (cloudy correction 2: the -n 256 form bakes
# in the prefill - the instrument-cost class): ONE server process per
# vehicle (the S0 class, the DEFAULT cache-ram - the slot's native
# context reuse, the S0 finding), two requests:
#   R1: max_tokens=1 (the warm prefill - establishes the slot + KV)
#   R2: max_tokens=256 (the decode step - the slot reuses the KV: the
#       prefill is the ~9.5 ms cache-hit class, stated, then the 256
#       decode tokens)
# THE DECODE STEP = R2. The per-op table = the [ggml-perf-sync] lines
# AFTER the R2 boundary (the second launch_slot line); the warm
# prefill's per-op lines (R1) are outside the table, stated.
# GATES: the offload line in every run; the two-sided coverage band on
# the R2 per-op sum vs the R2 wall (85-100% = a partition; > 100% =
# overlap, shape only; 100% exactly = the sync did not serialize, patch
# defect, VOID; < 85% = unaccounted GPU work remains, VOID - the
# blocked-instrument item for the operator, stated as a tooling gap,
# never as a hardware excuse); the remainder ALWAYS printed; the two
# vehicles' R2 walls side by side (the level pair - the instrument cost
# inside every number); DRY first with the resolved command lines; one
# directory per attempt (the clobber rule); the session START/DONE
# stamps; NO status lines while it runs (the stamps are the record).
# OUTPUT: the per-op table for the decode step (op class, ms, %, call
# count), the two vehicles' walls side by side, the coverage + remainder
# lines, the digest/offload lines. Bank: reports/p9-1218 + evidence,
# the manifest find-based, the identifier count printed next to cloudy's.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p9}
OUT=${OUT-$BASE/a$ATTEMPT}
SERVER_U=${SERVER_U-$HOME/llama.cpp/build-rocm/bin/llama-server}
SERVER_S=${SERVER_S-$HOME/llama.cpp/build-rocm-perf2/bin/llama-server}
M=${M-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}

# DRY=1: the resolved command lines + the digests (side-effect-free).
if [ "${DRY:-0}" = "1" ]; then
    echo "P9-DRY unpatched_server=$SERVER_U"
    echo "P9-DRY sync_server=$SERVER_S"
    echo "P9-DRY model=$M"
    echo "P9-DRY prompt=$PROMPT"
    echo "P9-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$M" 2>/dev/null | awk '{print "P9-DRY gguf_md5", $1}'
    sha256sum "$PROMPT" 2>/dev/null | cut -c1-16 | awk '{print "P9-DRY prompt_sha", $1}'
    md5sum "$SERVER_U" 2>/dev/null | awk '{print "P9-DRY unpatched_md5", $1}'
    md5sum "$SERVER_S" 2>/dev/null | awk '{print "P9-DRY sync_md5", $1}'
    echo "P9-DRY 1: $SERVER_U -m $M -ngl 99 -t 8 --port 59997 -v (then R1 max_tokens=1, R2 max_tokens=256 - the decode-only protocol, the slot's native context reuse)"
    echo "P9-DRY 2: GGML_PERF_SYNC=1 $SERVER_S -m $M -ngl 99 -t 8 --port 59998 -v (then R1 max_tokens=1, R2 max_tokens=256 - the decode step, the per-op-sync lines after the R2 boundary)"
    echo "P9-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi

[ -x "$SERVER_U" ] || { echo "P9-ABORT unpatched server missing"; exit 1; }
[ -x "$SERVER_S" ] || { echo "P9-ABORT sync server missing (the build did not land?)"; exit 1; }
[ -f "$M" ] || { echo "P9-ABORT model missing"; exit 1; }
[ -f "$PROMPT" ] || { echo "P9-ABORT prompt missing"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P9-ABORT $OUT exists and is non-empty (the clobber rule: one output dir per attempt - FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P9-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$M" | awk '{print "P9-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "P9-PROMPT-SHA", $1}'
md5sum "$SERVER_U" | awk '{print "P9-UNPATCHED-MD5", $1}'
md5sum "$SERVER_S" | awk '{print "P9-SYNC-MD5", $1}'

vehicle() {
    # $1 = tag, $2 = server bin, $3 = port, $4 = env ("" or "GGML_PERF_SYNC=1")
    local tag="$1" bin="$2" port="$3" env="$4"
    local log="$OUT/${tag}_server.log"
    local cmd="$bin -m $M -ngl 99 -t 8 --port $port -v"
    if [ -n "$env" ]; then cmd="$env $cmd"; fi
    echo "P9-RUN-CMD $tag: $cmd (then R1 max_tokens=1, R2 max_tokens=256 - the decode-only protocol)"
    if [ -n "$env" ]; then
        env "$env" timeout 900 "$bin" -m "$M" -ngl 99 -t 8 --port "$port" -v > "$log" 2>&1 &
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
        echo "P9-ABORT $tag: the server did not become ready (no listening line; the log is $log)"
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
    print("P9-%s %s prompt_n=%s prompt_ms=%s predicted_n=%s predicted_ms=%s cache_n=%s" % (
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
    echo "P9-RUN-RC $tag rc=$rcs"
    # the offload gate (every run)
    local off
    off=$(grep -c "offloaded 33/33 layers to GPU" "$log")
    if [ "$off" -ge 1 ]; then
        echo "P9-GATE1 $tag: offload line present ($off)"
    else
        echo "P9-GATE1-FAIL $tag: the offload line is MISSING - the run does not count (the CPU-build lesson)"
    fi
    return 0
}

vehicle unpatched "$SERVER_U" 59997 ""
vehicle sync "$SERVER_S" 59998 "GGML_PERF_SYNC=1"

# the read: the two vehicles' R2 walls side by side (the level pair),
# the per-op table for the decode step (the [ggml-perf-sync] lines
# AFTER the R2 boundary - the second launch_slot line), the two-sided
# coverage band applied by name, the remainder always printed
python3 - "$OUT" <<'PYEOF'
import json, os, re, sys
out = sys.argv[1]

walls = {}
for tag in ("unpatched", "sync"):
    p = os.path.join(out, "%s_walls.json" % tag)
    if os.path.exists(p):
        walls[tag] = json.load(open(p))

print("=" * 60)
print("P9-DECODE-STEP (R2: the warm prefill is outside the timed region - the slot's native context reuse, the S0 finding; the R2 prefill is the %s ms cache-hit class, stated)" %
      ("%.2f" % walls.get("sync", {}).get("R2_decode_step_prompt_ms", 0) if "sync" in walls else "N-A"))
# the two vehicles' walls side by side (BEFORE any per-op number)
if "unpatched" in walls and "sync" in walls:
    u = walls["unpatched"]; s = walls["sync"]
    uw = (u.get("R2_decode_step_prompt_ms") or 0) + (u.get("R2_predicted_ms") or 0)
    sw = (s.get("R2_decode_step_prompt_ms") or 0) + (s.get("R2_predicted_ms") or 0)
    if uw and sw:
        print("P9-WALL-PAIR (R2 decode step): unpatched=%.2f ms sync=%.2f ms instrument_cost=%+.2f ms (%+.2f%%)" % (
            uw, sw, sw - uw, (sw - uw) / uw * 100.0))
    print("P9-RATES unpatched: prefill-hit %.2f tok/s (%.2f ms / %s tok), decode %.2f tok/s (%.2f ms / %s tok)" % (
        (u.get("R2_cache_n") or 0) / (u.get("R2_decode_step_prompt_ms") or 1) * 1000 if u.get("R2_decode_step_prompt_ms") else 0,
        u.get("R2_decode_step_prompt_ms") or 0, u.get("R2_cache_n"),
        (u.get("R2_predicted_n") or 0) / (u.get("R2_predicted_ms") or 1) * 1000 if u.get("R2_predicted_ms") else 0,
        u.get("R2_predicted_ms") or 0, u.get("R2_predicted_n")))
    print("P9-RATES sync: prefill-hit %.2f tok/s (%.2f ms / %s tok), decode %.2f tok/s (%.2f ms / %s tok)" % (
        (s.get("R2_cache_n") or 0) / (s.get("R2_decode_step_prompt_ms") or 1) * 1000 if s.get("R2_decode_step_prompt_ms") else 0,
        s.get("R2_decode_step_prompt_ms") or 0, s.get("R2_cache_n"),
        (s.get("R2_predicted_n") or 0) / (s.get("R2_predicted_ms") or 1) * 1000 if s.get("R2_predicted_ms") else 0,
        s.get("R2_predicted_ms") or 0, s.get("R2_predicted_n")))
else:
    print("P9-WALL-PAIR MISSING (%s) - the run does not count" % walls.keys())

# the per-op table for the decode step (the sync vehicle's R2 lines)
logp = os.path.join(out, "sync_server.log")
if os.path.exists(logp):
    lines = open(logp, errors="replace").read().splitlines()
    # the R2 boundary: the second launch_slot line
    b = None
    seen = 0
    for i, ln in enumerate(lines):
        if "launch_slot" in ln:
            seen += 1
            if seen == 2:
                b = i
                break
    if b is None:
        print("P9-PEROP NOT-COMPUTED (the R2 boundary - the second launch_slot line - was not found; the run does not count)")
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
        tot = sum(v[0] for v in ops.values())
        s = walls.get("sync", {})
        sw = (s.get("R2_decode_step_prompt_ms") or 0) + (s.get("R2_predicted_ms") or 0)
        print("P9-DECODE-STEP-PEROP (n_op_lines=%d, the [cap] class = %d lines, the capture class stated; R2 wall=%.2f ms):" % (
            sum(v[1] for v in ops.values()), cap, sw))
        for k, (ms, cnt) in sorted(ops.items(), key=lambda kv: -kv[1][0]):
            print("  %-16s %10.2f ms  %6.2f%% of op-sum  %6.2f%% of R2 wall  n=%d" % (
                k, ms, ms / tot * 100.0 if tot else 0.0,
                ms / sw * 100.0 if sw else 0.0, cnt))
        # the two-sided band (cloudy's P8 ruling), applied by name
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
                verdict = "VOID (< 85% = unaccounted GPU work remains - the blocked-instrument item for the operator, stated as a tooling gap, never as a hardware excuse)"
            print("P9-COVERAGE: %.2f%% (%s) - remainder %.2f ms (always printed)" % (cov, verdict, rem))
        else:
            print("P9-COVERAGE: NOT-COMPUTED (no per-op sum or wall)")
else:
    print("P9-PEROP NOT-COMPUTED (the sync server log is missing)")
print("=" * 60)
PYEOF
rc=$?
echo "P9-READ-RC rc=$rc"

# the accumulated idle (the P8 finish 2026-12-18 13:56:57 UTC -> this launch)
python3 - <<'PYEOF'
from datetime import datetime, timezone
launch = datetime.now(timezone.utc)
base = datetime(2026, 12, 18, 13, 56, 57, tzinfo=timezone.utc)
gap = int((launch - base).total_seconds())
print("P9-TERMINAL accumulated-idle from the P8 finish (13:56:57 UTC) to this launch = %d s (%.1f min)" % (gap, gap / 60.0))
PYEOF

# the tree + diff identifier counts (the pattern set via the environment -
# the self-reference class: the literal set in this file IS the leak, the
# #40 incident; the ERE form - the BRE dead-guard class is corrected)
python3 - <<'PYEOF'
import subprocess, os
repo = os.path.expanduser("~/mlx-rocm")
pats = os.environ.get("P9_SCAN_PATS", "")
if not pats:
    print("P9-TERMINAL tree-identifier-count=NOT-RUN (the pattern set was not provided - the self-reference class; the record carries the operator's scan) diff-identifier-count=NOT-RUN")
else:
    tree = subprocess.run(["bash", "-c",
        "cd %s && git ls-files | xargs grep -cE '%s' 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}'" % (repo, pats)],
        capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["bash", "-c",
        "cd %s && git log --oneline -3 --name-only | grep -E '\\.(py|sh|hip|md)$' | sort -u | xargs -r grep -cE '%s' 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}'" % (repo, pats)],
        capture_output=True, text=True).stdout.strip()
    print("P9-TERMINAL tree-identifier-count=%s (the standing rule: zero at the tip) diff-identifier-count=%s (the p9 commits' content)" % (tree, diff))
PYEOF
echo "P9-DONE $(date -u +%H:%M:%S) rc=$rc"
echo "P9-RESULT-FILES $(find "$OUT" -type f | wc -l)"