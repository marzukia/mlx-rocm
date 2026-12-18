#!/bin/bash
# p6_queue.sh (cloudy 12-18, the re-scoped no-gaps queue runner, ONE
# script, launch once with nohup, ~20-25 min of GPU, must not pause
# for a human): the remaining work back to back, each step in its OWN
# directory named by step + attempt, each with its own START/DONE
# stamps, a single terminal at the end that lists every step's
# stamps, result-file counts and gate outcomes.
#
# ORDER (cloudy's re-scope, the t4107 direction audit):
# S0 (FIRST): does the reference pay our penalty? ONE server
#    process (the reference vehicle build-rocm, f10ff3b, the 12-09
#    anchor vehicle), the same gguf 638ab78d..., the same prompt sha
#    d28eebde..., --cache-ram 0 (the prompt cache disabled - every
#    prefill is full, stated): (a) a prefill with NO prior work
#    (max_tokens=1; the 1-token decode after it is the negligible
#    prior work, the N=1 class, stated) - expect the prefill-only
#    class 103.07/103.80; (b) a 512-token generation (max_tokens=512,
#    the prior work); (c) a FRESH prefill after it (max_tokens=1) -
#    the alternating form, exactly what our battery does (the
#    context persists on the slot - the attention span is the
#    named confound, stated); (d) a prefill with NO generation work
#    between c and d (max_tokens=1) - the confound control: the
#    attention-length effect of +978 context with no prior work.
#    PRE-REGISTERED, no discretion: delta_b = wall_c - wall_a,
#    delta_d = wall_d - wall_c. delta_b <= 3% of wall_a -> the
#    reference does NOT pay the penalty (our 12-24 ms is a real
#    product defect in our library; the anomaly stays the top target
#    with a fix to build). delta_b >= 10% -> the raw symmetric read;
#    the confound control decides: delta_d >= 10% -> the observed
#    delta is the attention-length class (the context-persistence
#    confound), not a penalty - unjudged, all four walls printed;
#    delta_d < 3% -> the reference pays the penalty (the phenomenon
#    is SYMMETRIC across engines - the measurement-contamination
#    reading wins; the kernel work moves to number one). 3-10% ->
#    unjudged, all four walls printed, both deltas stated. The
#    confound-subtracted estimate delta_b - delta_d is printed as an
#    estimate, not a verdict. GATE: the offload line
#    ("offloaded 33/33 layers to GPU") must be in the server log or
#    the run does not count (the pre-flight rule, stated).
# S1 P3l (the prize sizing, 1 run ~2 min, graded regime, dequant
#    cache ON, the c2b venv db23de31, memory triple before/after
#    each action): (a) N=512 prior work, no reset - GATE: must land
#    in the ~173 ms class (the P2/P3b/P3d graded wall 173.1/172.48/
#    173.57, the P3f N=512 172.37/172.92 class), otherwise print
#    "P3l PRIZE VOID" and continue; (b) N=512 + the allocator-cache
#    release (mx.clear_cache()), no reload - the graded prize (if
#    ~149-150 the recovery is 23.8-24.8 ms = 13.8-14.3% of the
#    173.1 ms wall = 52-54% of the 45.88 ms the 80% floor needs);
#    (c) N=512 + allocate/free ONE 124 MB block, no release call -
#    the separator (both b and c clean = block-size fit, fix in
#    allocator policy; b clean, c dirty = the release is the point,
#    fix at the prefill boundary in the generate path; b dirty = the
#    N=2 result was a boundary case, say so and stop chasing this
#    thread).
# S4 P6 round 2 (the 7-face battery, 7 runs, one directory per run,
#    the repo driver by path, the wheel + lib digest per run, the
#    round-1 vehicle /home/andryo/.venvs/mlx-rocm 38d408df = the
#    w1bat vehicle, zero source diff, stated): GATE: any gate1
#    identity mismatch against round 1 (the w1bat bank) marks that
#    face PROVISIONAL in the log and the run continues. The step
#    that gates the chart.
# S2 the unpatched-vs-patched prefill wall pair (the >3% rule, the
#    re-verification on the REBUILT patched binary 70ac00b1 - the
#    p5c-perf branch, the ROCm reconfigure fix + the two compile
#    fixes; the unpatched vehicle build-rocm, f10ff3b): same gguf,
#    same prompt, same command (the -n 0 prefill-only form), both
#    command lines stamped verbatim, both digests stamped. GATE 1
#    (the pre-flight rule): the offload line ("offloaded 33/33
#    layers to GPU") must print in BOTH runs or the run does not
#    count (SPLIT VOID, said). GATE 2: more than 3% apart = print
#    "SPLIT VOID" and skip S5 only.
# S5 the kernel-split run under the coverage guard (only if S2 did
#    not fire SPLIT VOID): GGML_PERF=1 on the patched binary, the
#    -n 0 prefill-only form, the kernel sum, the wall total, the
#    coverage ratio (valid at >= 85%), the unaccounted remainder
#    always printed; then the matmul ratio with BOTH totals named
#    (our 62.1 ms GEMM/dequant share - the P1 in-model full-QMM
#    bucket, the db23de31 build, the c2b venv, med3, the 12-18 bank
#    - over their GEMM-class kernels = the [ggml-perf] mul_mat-class
#    op sum from this run; <=1.0 dead, >=1.15 live with the prize in
#    ms, between unjudged).
#
# RULES: one step's failure stops only the steps that depend on it
# (S5 depends on S2) and the script prints the reason; the DRY
# pre-flight prints the resolved command lines + the digests once,
# at the top, into the queue log, side-effect-free (no mkdir, no
# GPU); no step reuses another step's directory (the clobber rule:
# a step whose directory already exists and is non-empty is
# BLOCKED, not re-run); a step that errors is stamped BLOCKED with
# the reason and the queue continues (a half-run queue beats an
# idle card).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/q}
S0OUT=$BASE/s0_a$ATTEMPT
S1OUT=$BASE/s1_a$ATTEMPT
S2OUT=$BASE/s2_a$ATTEMPT
S4OUT=$BASE/s4_a$ATTEMPT
S5OUT=$BASE/s5_a$ATTEMPT
VENV_C2B=$HOME/.venvs/mlx-rocm-c2b/bin/python
VENV_BASE=$HOME/.venvs/mlx-rocm/bin/python
REPO=$HOME/mlx-rocm
PATCHED=$HOME/llama.cpp/build-rocm-perf/bin/llama-cli
UNPATCHED=$HOME/llama.cpp/build-rocm/bin/llama-cli
SERVER=$HOME/llama.cpp/build-rocm/bin/llama-server
M=$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf
PROMPT=$REPO/harness/battery/identity_prompt.txt
BUILDLOG=${BUILDLOG-/tmp/p5c_rebuild4.log}
R1BANK=$REPO/evidence/w1bat-1218
QL=$BASE/queue_a$ATTEMPT.log

# DRY pre-flight (side-effect-free: the resolved command lines + the
# digests, once, at the top, no GPU, no mkdir)
if [ "${DRY:-0}" = "1" ]; then
    echo "Q-DRY s0: $SERVER -m $M -ngl 99 -t 8 --cache-ram 0 --port 59999 -v > $S0OUT/s0_server.log 2>&1 (ONE process; then 4 /completions requests: A max_tokens=1 (no prior work), B max_tokens=512 (the prior work), C max_tokens=1 (the post-decode prefill, the context persists - the named confound), D max_tokens=1 (the confound control, no generation between C and D))"
    echo "Q-DRY s0: the prompt sha is stamped at the top of the queue log (the same $PROMPT)"
    md5sum "$M" | awk '{print "Q-DRY gguf_md5", $1}'
    md5sum "$UNPATCHED" 2>/dev/null | awk '{print "Q-DRY s0/s2 unpatched_md5", $1}'
    md5sum "$PATCHED" 2>/dev/null | awk '{print "Q-DRY s2/s5 patched_md5", $1}'
    echo "Q-DRY s1: P3L_OUT=$S1OUT $VENV_C2B $REPO/harness/p3l_carrier.py > $S1OUT/p3l.out 2>&1"
    md5sum "$REPO/harness/p3l_carrier.py" 2>/dev/null | awk '{print "Q-DRY s1 script_md5", $1}'
    "$VENV_C2B" -c "import importlib.metadata as m; print('Q-DRY s1 wheel', m.version('mlx'))" 2>/dev/null
    "$VENV_BASE" -c "import importlib.metadata as m; print('Q-DRY s4 wheel', m.version('mlx'))" 2>/dev/null
    for v in "$VENV_C2B" "$VENV_BASE"; do
        d=$(dirname "$(dirname "$v")"); l="$d/lib/python3.14/site-packages/mlx/lib/libmlx.so"
        md5sum "$l" 2>/dev/null | awk '{print "Q-DRY libmlx_md5", $1}'
    done
    echo "Q-DRY s2: $UNPATCHED -m $M -p <prompt> -n 0 --temp 0 -ngl 99 -t 8 -v > $S2OUT/s2_unpatched.out 2>&1"
    echo "Q-DRY s2: $PATCHED -m $M -p <prompt> -n 0 --temp 0 -ngl 99 -t 8 -v > $S2OUT/s2_patched.out 2>&1"
    grep -a "P5CRB4-DONE" "$BUILDLOG" 2>/dev/null | tail -1 || echo "Q-DRY s2 build: P5CRB4-DONE not in $BUILDLOG (the preflight will wait)"
    grep -aE "GGML_AVAILABLE_BACKENDS" "$HOME/llama.cpp/build-rocm-perf/CMakeCache.txt" 2>/dev/null
    echo "Q-DRY s4: $VENV_BASE $REPO/harness/battery_driver.py <face> <src> $S4OUT/<face> <face> (7 faces, one dir each; the round-1 bank $R1BANK)"
    echo "Q-DRY s5: GGML_PERF=1 $PATCHED -m $M -p <prompt> -n 0 --temp 0 -ngl 99 -t 8 -v > $S5OUT/s5.out 2>&1"
    echo "Q-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi

mkdir -p "$BASE"
exec > >(tee -a "$QL") 2>&1
echo "Q-QUEUE-START $(date -u +%H:%M:%S) attempt=$ATTEMPT base=$BASE"
echo "Q-QUEUE-BOX $(date -u +%H:%M:%S) host=$(hostname) user=$(whoami)"
md5sum "$M" | awk '{print "Q-QUEUE-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "Q-QUEUE-PROMPT-SHA", $1}'

step_begin() { local var="S$1OUT"; echo "Q-$1-START $(date -u +%H:%M:%S) out=${!var}"; }
step_end()   { echo "Q-$1-DONE $(date -u +%H:%M:%S) state=$2"; }
blocked()    { echo "Q-$1-BLOCKED $(date -u +%H:%M:%S) reason: $2"; step_end "$1" "BLOCKED"; }
mkdir_fresh() {
    if [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null)" ]; then return 1; fi
    mkdir -p "$1"
    return 0
}

# ============================ S0: the reference penalty question ============================
step_begin S0
if mkdir_fresh "$S0OUT"; then
    echo "Q-S0-CMD $SERVER -m $M -ngl 99 -t 8 --cache-ram 0 --port 59999 -v"
    timeout 600 "$SERVER" -m "$M" -ngl 99 -t 8 --cache-ram 0 --port 59999 -v > "$S0OUT/s0_server.log" 2>&1 &
    SRVPID=$!
    # wait for the server (up to 3 min): the "listening on" line in the log
    ready=0
    for i in $(seq 1 90); do
        grep -q "listening on" "$S0OUT/s0_server.log" 2>/dev/null && { ready=1; break; }
        kill -0 $SRVPID 2>/dev/null || break
        sleep 2
    done
    if [ "$ready" != "1" ]; then
        blocked S0 "the server did not become ready (no listening line; the log is $S0OUT/s0_server.log)"
        kill $SRVPID 2>/dev/null
        wait $SRVPID 2>/dev/null
    else
        python3 - "$S0OUT" "$PROMPT" <<'PYEOF'
import json, os, sys, time, urllib.request
out, prompt_path = sys.argv[1], sys.argv[2]
prompt = open(prompt_path).read()
def req(max_tokens, tag):
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "stream": False,
                      "ignore_eos": True, "temperature": 0}).encode()
    r = urllib.request.urlopen("http://127.0.0.1:59999/completions",
                               data=body, timeout=600)
    d = json.loads(r.read())
    t = d.get("timings", {})
    print("Q-S0-%s prompt_n=%s prompt_ms=%s cache_n=%s" % (
        tag, t.get("prompt_n"), t.get("prompt_ms"), t.get("cache_n")), flush=True)
    return t
ta = req(1, "A (no prior work)")
tb = req(512, "B (the 512-token generation, the prior work)")
tc = req(1, "C (the post-decode prefill, the context persists - the named confound)")
td = req(1, "D (the confound control: no generation work between C and D)")
wa, wc, wd = ta.get("prompt_ms"), tc.get("prompt_ms"), td.get("prompt_ms")
open(os.path.join(out, "s0_walls.json"), "w").write(json.dumps(
    {"A_no_prior_work_ms": wa, "B_prefill_before_generation_ms": tb.get("prompt_ms"),
     "C_post_decode_ms": wc, "D_confound_control_ms": wd,
     "cache_n": {"A": ta.get("cache_n"), "B": tb.get("cache_n"),
                 "C": tc.get("cache_n"), "D": td.get("cache_n")}}, indent=1))
if None in (wa, wc, wd):
    print("Q-S0-READ NOT PARSED (walls: %s) - the run does not count, said" % (wa, wc, wd))
else:
    db = (wc - wa) / wa * 100.0
    dd = (wd - wc) / wa * 100.0
    print("Q-S0-READ wall_a=%.2f wall_c=%.2f wall_d=%.2f (wall_b_prefill=%.2f) delta_b=%+.1f%% delta_d=%+.1f%% (of wall_a)" % (
        wa, wc, wd, tb.get("prompt_ms") or -1, db, dd))
    print("Q-S0-ESTIMATE confound-subtracted penalty signal = delta_b - delta_d = %+.1f%% (an estimate, not a verdict)" % (db - dd))
    if db <= 3.0:
        print("Q-S0-VERDICT the reference does NOT pay the penalty (the post-decode prefill is within ~3%% of the prefill-only class) - our 12-24 ms is a real product defect in our library; the anomaly stays the top target with a fix to build")
    elif db >= 10.0:
        if dd >= 10.0:
            print("Q-S0-VERDICT delta_b is the attention-length class (the context-persistence confound: delta_d %+.1f%% with NO generation work) - unjudged, all four walls printed" % dd)
        else:
            print("Q-S0-VERDICT the reference pays the penalty (delta_b %+.1f%%, the confound control delta_d only %+.1f%%) - the phenomenon is SYMMETRIC across engines; the measurement-contamination reading wins; the kernel work moves to number one" % (db, dd))
    else:
        print("Q-S0-VERDICT unjudged (delta_b %+.1f%% is between 3 and 10) - all four walls printed, both deltas stated" % db)
PYEOF
        rc=$?
        kill $SRVPID 2>/dev/null
        wait $SRVPID 2>/dev/null
        echo "Q-S0-RC rc=$rc"
        grep -c "offloaded 33/33 layers to GPU" "$S0OUT/s0_server.log" | awk '{print "Q-S0-OFFLOAD-LINES", $1}'
        if ! grep -q "offloaded 33/33 layers to GPU" "$S0OUT/s0_server.log"; then
            echo "Q-S0-GATE the offload line is ABSENT - the run does not count (the pre-flight rule, said)"
        fi
        step_end S0 "rc=$rc"
    fi
fi

# ============================ S1: P3l ============================
step_begin S1
if mkdir_fresh "$S1OUT"; then
    P3L_OUT="$S1OUT" timeout 900 "$VENV_C2B" "$REPO/harness/p3l_carrier.py" > "$S1OUT/p3l.out" 2>&1
    rc=$?
    echo "Q-S1-RC rc=$rc"
    s1read=$(python3 - "$S1OUT" <<'PYEOF'
import json, os, sys
out = sys.argv[1]
vals = {}
for arm in ("control_N512", "clearcache_N512", "alloffree_N512"):
    try:
        vals[arm] = json.load(open(os.path.join(out, arm + ".json")))["med3"]["region_ms"]
    except Exception as e:
        vals[arm] = None
        print("Q-S1-READ %s NOT-PARSED (%s)" % (arm, e))
for arm in ("control_N512", "clearcache_N512", "alloffree_N512"):
    v = vals[arm]
    if v is not None:
        print("Q-S1-READ %s region_med3=%.2f ms" % (arm, v))
c, b, cc = vals["control_N512"], vals["clearcache_N512"], vals["alloffree_N512"]
if c is None:
    print("P3l PRIZE VOID (the control did not parse - the run is void, said; continuing)")
elif not (170.0 <= c <= 176.0):
    print("P3l PRIZE VOID (control=%.2f ms, not the ~173 class - the run is void, said; continuing)" % c)
else:
    print("Q-S1-GATE control=%.2f ms IN THE ~173 CLASS (the P2/P3b/P3d graded wall, the P3f N=512 class)" % c)
    def state(v):
        if v is None: return "not-parsed"
        if 148.0 <= v <= 152.0: return "clean"
        if v >= 160.0: return "dirty"
        return "unjudged (%.2f, between the classes)" % v
    sb, sc = state(b), state(cc)
    print("Q-S1-READ arm(b) clearcache=%s arm(c) alloffree=%s (control %.2f; delta b %.2f ms, delta c %.2f ms)" % (
        sb, sc, c, (c - b if b else 0.0), (c - cc if cc else 0.0)))
    if sb == "clean" and sc == "clean":
        print("Q-S1-VERDICT both b and c clean = block-size fit: the fix is in the allocator policy (the pre-registered read)")
    elif sb == "clean":
        print("Q-S1-VERDICT b clean, c %s = the release is the point: the fix is at the prefill boundary in the generate path (the pre-registered read)" % sc)
    elif sb == "dirty":
        print("Q-S1-VERDICT b dirty = the N=2 result was a boundary case: say so and stop chasing this thread (the pre-registered read)")
    else:
        print("Q-S1-VERDICT b %s, c %s - outside the pre-registered branches, said as unjudged" % (sb, sc))
PYEOF
)
    echo "$s1read"
    step_end S1 "rc=$rc"
else
    blocked S1 "the directory $S1OUT already exists (the clobber rule - one output dir per attempt)"
fi

# ============================ S4: P6 round 2 ============================
step_begin S4
if mkdir_fresh "$S4OUT"; then
    FACES="llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit
phi4-mini:models/Phi-4-mini-instruct-q8full
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit
llama31-8b:mlx-community/Llama-3.1-8B-Instruct-4bit
gemma-4-e4b:models/gemma-4-e4b-it-4bit
qwen35-4b:models/Qwen3.5-4B-4bit
nemotron-e4b:models/Nemotron-3.5-Bolt-E4B-4bit"
    echo "$FACES" | while IFS=: read -r id src; do
        echo "Q-S4-RUN $id $(date -u +%H:%M:%S) out=$S4OUT/$id"
        "$VENV_BASE" "$REPO/harness/battery_driver.py" "$id" "$src" "$S4OUT/$id" "$id" > "$S4OUT/$id/$id.log" 2>&1
        echo "Q-S4-RUN-RC $id rc=$?"
    done
    s4read=$(python3 - "$S4OUT" "$R1BANK" <<'PYEOF'
import json, os, sys
out, r1 = sys.argv[1], sys.argv[2]
for id in ("llama32-3b", "phi4-mini", "mistral-7b", "llama31-8b",
          "gemma-4-e4b", "qwen35-4b", "nemotron-e4b"):
    p2 = os.path.join(out, id, id + ".json")
    p1 = os.path.join(r1, id + ".json")
    if not (os.path.exists(p2) and os.path.exists(p1)):
        print("Q-S4-GATE %s NOT-PARSED (round2=%s round1=%s)" % (id, os.path.exists(p2), os.path.exists(p1)))
        continue
    g2 = {g["length"]: g for g in json.load(open(p2))["gate1"]}
    g1 = {g["length"]: g for g in json.load(open(p1))["gate1"]}
    bad = []
    for lg in ("id128", "idfull"):
        a, b = g2.get(lg), g1.get(lg)
        if not a or not b:
            bad.append("%s (missing)" % lg)
            continue
        if a.get("identity") != b.get("identity") or a.get("failures") != b.get("failures"):
            bad.append("%s (r2=%s r1=%s)" % (lg, a.get("identity"), b.get("identity")))
    if bad:
        print("Q-S4-PROVISIONAL %s: gate1 identity mismatch vs round 1: %s" % (id, "; ".join(bad)))
    else:
        print("Q-S4-GATE %s gate1 identity MATCHES round 1" % id)
PYEOF
)
    echo "$s4read"
    step_end S4 "done"
else
    blocked S4 "the directory $S4OUT already exists (the clobber rule)"
fi

# ============================ S2: the pair (the re-verification) ============================
SPLIT_VOID=0
step_begin S2
if [ ! -f "$BUILDLOG" ] || ! grep -aq "P5CRB4-DONE" "$BUILDLOG"; then
    echo "Q-S2-PREFLIGHT the rebuild is not done (P5CRB4-DONE absent) - waiting up to 10 min"
    for i in $(seq 1 40); do
        grep -aq "P5CRB4-DONE" "$BUILDLOG" 2>/dev/null && break
        sleep 15
    done
fi
if [ ! -f "$BUILDLOG" ] || ! grep -aq "P5CRB4-DONE" "$BUILDLOG"; then
    blocked S2 "the rebuild is not done after the 10 min wait (P5CRB4-DONE absent in $BUILDLOG) - SPLIT VOID, S5 skipped"
    SPLIT_VOID=1
elif ! grep -aq "P5CRB4-MAKE rc=0" "$BUILDLOG"; then
    blocked S2 "the rebuild stamp is not clean (P5CRB4-MAKE rc=0 absent in $BUILDLOG) - SPLIT VOID, S5 skipped"
    SPLIT_VOID=1
elif ! grep -a "GGML_AVAILABLE_BACKENDS" "$HOME/llama.cpp/build-rocm-perf/CMakeCache.txt" 2>/dev/null | grep -q "ggml-hip"; then
    blocked S2 "the rebuilt cache does NOT carry ggml-hip (the CPU-only build class) - SPLIT VOID, S5 skipped"
    SPLIT_VOID=1
fi
if [ "$SPLIT_VOID" = "0" ]; then
    if mkdir_fresh "$S2OUT"; then
        md5sum "$UNPATCHED" | awk '{print "Q-S2-UNPATCHED-MD5", $1}'
        md5sum "$PATCHED" | awk '{print "Q-S2-PATCHED-MD5", $1}'
        echo "Q-S2-UNPATCHED-CMD $UNPATCHED -m $M -p $(cat "$PROMPT") -n 0 --temp 0 -ngl 99 -t 8 -v"
        timeout 1500 "$UNPATCHED" -m "$M" -p "$(cat "$PROMPT")" -n 0 --temp 0 -ngl 99 -t 8 -v > "$S2OUT/s2_unpatched.out" 2>&1
        echo "Q-S2-UNPATCHED-RC rc=$?"
        grep -E "prompt eval time" "$S2OUT/s2_unpatched.out" | head -2
        grep -c "offloaded 33/33 layers to GPU" "$S2OUT/s2_unpatched.out" | awk '{print "Q-S2-UNPATCHED-OFFLOAD-LINES", $1}'
        echo "Q-S2-PATCHED-CMD $PATCHED -m $M -p $(cat "$PROMPT") -n 0 --temp 0 -ngl 99 -t 8 -v"
        timeout 1500 "$PATCHED" -m "$M" -p "$(cat "$PROMPT")" -n 0 --temp 0 -ngl 99 -t 8 -v > "$S2OUT/s2_patched.out" 2>&1
        echo "Q-S2-PATCHED-RC rc=$?"
        grep -E "prompt eval time" "$S2OUT/s2_patched.out" | head -2
        grep -c "offloaded 33/33 layers to GPU" "$S2OUT/s2_patched.out" | awk '{print "Q-S2-PATCHED-OFFLOAD-LINES", $1}'
        s2read=$(python3 - "$S2OUT" <<'PYEOF'
import os, re, sys
out = sys.argv[1]
walls = {}
offload = {}
for tag in ("unpatched", "patched"):
    p = os.path.join(out, "s2_%s.out" % tag)
    for ln in open(p):
        m = re.search(r"prompt eval time =\s+([0-9.]+) ms", ln)
        if m:
            walls[tag] = float(m.group(1))
        if "offloaded 33/33 layers to GPU" in ln:
            offload[tag] = True
if not offload.get("unpatched") or not offload.get("patched"):
    print("Q-S2-OFFLOAD-GATE the offload line is missing in %s - the run does not count, said" % (
        [t for t in ("unpatched", "patched") if not offload.get(t)]))
if "unpatched" in walls and "patched" in walls:
    u, p = walls["unpatched"], walls["patched"]
    d = (p - u) / u * 100.0
    print("Q-S2-PAIR unpatched_ms=%.2f patched_ms=%.2f delta=%+.1f%% within_3pct=%s" % (u, p, d, "YES" if abs(d) <= 3.0 else "NO"))
    if abs(d) > 3.0:
        print("SPLIT VOID (the instrument changes the measurement by more than 3%% - said immediately; S5 is skipped)")
else:
    print("Q-S2-PAIR walls missing: %s" % walls)
    print("SPLIT VOID (a wall did not print - the pair is void, said; S5 is skipped)")
PYEOF
)
        echo "$s2read"
        if echo "$s2read" | grep -q "SPLIT VOID\|does not count"; then
            SPLIT_VOID=1
        fi
        step_end S2 "done"
    else
        blocked S2 "the directory $S2OUT already exists (the clobber rule)"
        SPLIT_VOID=1
    fi
fi

# ============================ S5: the kernel split ============================
if [ "$SPLIT_VOID" = "1" ]; then
    blocked S5 "SPLIT VOID fired at S2 (the >3% rule, the offload gate, or the build preflight) - S5 is skipped, the reason stands"
else
    step_begin S5
    if mkdir_fresh "$S5OUT"; then
        echo "Q-S5-CMD GGML_PERF=1 $PATCHED -m $M -p $(cat "$PROMPT") -n 0 --temp 0 -ngl 99 -t 8 -v"
        GGML_PERF=1 timeout 1500 "$PATCHED" -m "$M" -p "$(cat "$PROMPT")" -n 0 --temp 0 -ngl 99 -t 8 -v > "$S5OUT/s5.out" 2>&1
        echo "Q-S5-RC rc=$?"
        grep -c "offloaded 33/33 layers to GPU" "$S5OUT/s5.out" | awk '{print "Q-S5-OFFLOAD-LINES", $1}'
        s5read=$(python3 - "$S5OUT" <<'PYEOF'
import os, re, sys
out = sys.argv[1]
wall = None
ops = []
graph = []
offload = False
for ln in open(os.path.join(out, "s5.out")):
    m = re.search(r"prompt eval time =\s+([0-9.]+) ms", ln)
    if m:
        wall = float(m.group(1))
    m = re.match(r"\[ggml-perf\] (\S+) ([0-9.]+)", ln)
    if m:
        ops.append((m.group(1), float(m.group(2))))
    m = re.match(r"\[ggml-perf-graph\] sum_ms=([0-9.]+) ops=(\d+) sync_tail_ms=([0-9.]+)", ln)
    if m:
        graph.append((float(m.group(1)), int(m.group(2)), float(m.group(3))))
    if "offloaded 33/33 layers to GPU" in ln:
        offload = True
if not offload:
    print("Q-S5-OFFLOAD-GATE the offload line is missing - the run does not count, said")
if wall is None or not graph:
    print("Q-S5-COVERAGE NOT PARSED (wall=%s, graph lines=%d) - the split is VOID, said" % (wall, len(graph)))
    sys.exit(0)
gsum, gops, tail = graph[-1]
opsum = sum(x[1] for x in ops)
gemm = sum(ms for name, ms in ops if name.startswith("mul_mat") or name == "dot")
coverage = gsum / wall * 100.0
remainder = wall - gsum
print("Q-S5-COVERAGE kernel_sum=%.2f ms (the graph total; the per-op sum cross-check %.2f ms over %d ops, sync_tail %.2f ms) wall=%.2f ms coverage=%.1f%% valid=%s remainder=%.2f ms (always printed)" % (
    gsum, opsum, gops, tail, wall, coverage,
    "YES" if coverage >= 85.0 else "NO - the split is VOID, said", remainder))
our = 62.1  # the P1 in-model full-QMM bucket (the db23de31 build, the c2b venv, med3, the 12-18 bank)
if gemm > 0:
    ratio = our / gemm
    if ratio <= 1.0:
        verdict = "DEAD (our GEMM/dequant share is <= their GEMM-class kernels - the matmul lever is dead on a real comparison)"
    elif ratio >= 1.15:
        verdict = "LIVE (the prize in ms: %.2f ms = our %.2f - their %.2f; the matmul lever is live)" % (our - gemm, our, gemm)
    else:
        verdict = "UNJUDGED (between 1.0 and 1.15)"
    print("Q-S5-RATIO our_GEMM_dequant=%.2f ms (P1 in-model full-QMM, db23de31, c2b venv, med3, the 12-18 bank) their_gemm_class=%.2f ms (the [ggml-perf] mul_mat-class sum, this run) ratio=%.3f -> %s" % (our, gemm, ratio, verdict))
else:
    print("Q-S5-RATIO their_gemm_class=0 (no mul_mat-class ops in the [ggml-perf] lines - the ratio is undefined, said)")
PYEOF
)
        echo "$s5read"
        step_end S5 "done"
    else
        blocked S5 "the directory $S5OUT already exists (the clobber rule)"
    fi
fi

# ============================ the terminal ============================
echo "Q-TERMINAL $(date -u +%H:%M:%S) attempt=$ATTEMPT"
for s in S0 S1 S4 S2 S5; do
    var="S${s}OUT"
    d=${!var}
    if [ -d "$d" ]; then
        n=$(find "$d" -type f | wc -l)
        echo "Q-TERMINAL $s files=$n start=$(grep -a "Q-$s-START" "$QL" 2>/dev/null | head -1 | cut -d' ' -f2) done=$(grep -a -E "Q-$s-(DONE|BLOCKED)" "$QL" 2>/dev/null | tail -1)"
    else
        echo "Q-TERMINAL $s files=0 (no directory - BLOCKED before mkdir, the reason is in the log above)"
    fi
done
echo "Q-QUEUE-DONE $(date -u +%H:%M:%S)"
