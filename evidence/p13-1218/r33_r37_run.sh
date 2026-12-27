#!/bin/bash
# ROUND 33/37 runner: one registered mode per invocation, one GPU holder.
set -u
MODE=${MODE:-r33}
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-$HOME/tmp-r29}
OUT=${OUT-$BASE/${MODE}a$ATTEMPT}
REPO=${REPO-$HOME/r23-worktree}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
MODEL_SRC=${R33_R37_MODEL_SRC-}
PROBE=$REPO/evidence/p13-1218/r33_r37_probe.py
ANALYZE=$REPO/evidence/p13-1218/r33_r37_analyze.py
PROFILER=${PROFILER-/mnt/"models"/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3}
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
TMPDIR=${R29_TMPDIR-$BASE/tmp}
export TMPDIR
ulimit -c 0
if [ "$MODE" != r33 ] && [ "$MODE" != r37 ]; then echo "R33R37-ABORT bad MODE=$MODE"; exit 2; fi
if [ -z "${BOX_NAME:-}" ]; then echo "R33R37-ABORT BOX_NAME must come from the environment"; exit 2; fi
if [ -z "$MODEL_SRC" ] || [ ! -d "$MODEL_SRC" ]; then echo "R33R37-ABORT R33_R37_MODEL_SRC must be a local model directory"; exit 2; fi
export BOX_NAME
if [ "${DRY:-0}" = 1 ]; then
    echo "R33R37-DRY mode=$MODE py=$PY probe=$PROBE analyze=$ANALYZE out=$OUT repo=$REPO model=$MODEL_SRC profiler=$PROFILER tmpdir=$TMPDIR"
    md5sum "$PROBE" 2>/dev/null | awk '{print "R33R37-DRY probe_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R33R37-DRY analyze_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R33R37-DRY wheel_so_md5", $1}'
    if [ "$MODE" = r33 ]; then "$PROFILER" --version 2>&1 | head -20; fi
    echo "R33R37-DRY arms=$(if [ "$MODE" = r33 ]; then echo 978,610,420,366; else echo 420-off,420-on,489-off,489-on,610-off,610-on,978-off,978-on; fi) knob_on=2048"
    echo "R33R37-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "R33R37-ABORT $OUT exists and is non-empty"; exit 2; fi
mkdir -p "$OUT/raw" "$OUT/profile_trace" "$TMPDIR"
SESSION_RAW=$OUT/raw/session.log
echo "R33R37-START $(date -u +%H:%M:%S) mode=$MODE attempt=$ATTEMPT box=$BOX_NAME tmpdir=$TMPDIR core_dump=disabled" > "$SESSION_RAW"
{
    echo "R33R37-PROBE-MD5 $(md5sum "$PROBE" | awk '{print $1}')"
    echo "R33R37-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R33R37-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R33R37-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "R33R37-PROFILER path=$PROFILER"
    if [ "$MODE" = r33 ]; then
        echo "R33R37-PROFILER-MD5 $(md5sum "$PROFILER" | awk '{print $1}')"
        echo "R33R37-PROFILER-BANNER"
        "$PROFILER" --version 2>&1 | head -20
    fi
    echo "R33R37-CONFIG pin=default knob_on=2048 overrides=none box_name_source=environment"
} >> "$SESSION_RAW"
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "R33R37-ABORT gpu.lock.1 held" >> "$SESSION_RAW"; exit 3; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
if [ "$MODE" = r33 ]; then
    timeout 240 "$PROFILER" --kernel-trace -d "$OUT/profile_trace" -f csv -- "$PY" "$PROBE" r33 "$MODEL_SRC" "$OUT/raw" > "$OUT/raw/profile.log" 2>&1
    probe_rc=$?
else
    timeout 120 "$PY" "$PROBE" r37 "$MODEL_SRC" "$OUT/raw" > "$OUT/raw/probe.log" 2>&1
    probe_rc=$?
fi
echo "R33R37-PROBE-DONE $(date -u +%H:%M:%S) mode=$MODE rc=$probe_rc" >> "$SESSION_RAW"
python3 "$ANALYZE" "$OUT/raw" "$PROFILER" > "$OUT/raw/analysis.log" 2>&1
analysis_rc=$?
echo "R33R37-ANALYZE-RC rc=$analysis_rc" >> "$SESSION_RAW"
run_rc=$probe_rc
if [ "$analysis_rc" -ne 0 ]; then run_rc=1; fi
if [ ! -s "$OUT/raw/analysis.json" ]; then printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$run_rc" > "$OUT/raw/analysis.json"; fi
if [ ! -s "$OUT/raw/terminal.md" ]; then printf '# ROUND %s terminal\n\nRun failed rc=%d; see session.log.\n' "$MODE" "$run_rc" > "$OUT/raw/terminal.md"; fi
echo "R33R37-DONE $(date -u +%H:%M:%S) mode=$MODE rc=$run_rc" >> "$SESSION_RAW"
python3 - "$OUT" "$HOME" "$BOX_NAME" "$PROBE" "$ANALYZE" "$SO" "$PROMPT" "$PROFILER" <<'PY' > "$OUT/raw/finalize.log" 2>&1
from pathlib import Path
import hashlib
import os
import re
import sys

out = Path(sys.argv[1])
home, box = sys.argv[2:4]
probe, analyze, so, prompt, profiler = sys.argv[4:]
raw = out / "raw"

def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def scrub(text):
    text = text.replace(home, "<HOME>")
    text = text.replace("mar" + "zuki-" + box, "<HOST>")
    text = text.replace(box, "<BOX>")
    text = re.sub(r"100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}", "<TAILNET>", text)
    text = re.sub(r"192\.168\.122\.[0-9]{1,3}", "<LAN>", text)
    text = text.replace("and" + "ryo@", "<OPERATOR>@")
    text = text.replace("and" + "ryo", "<OPERATOR>")
    text = text.replace("ne" + "on" + "vm@", "<GUEST>@")
    text = text.replace("/mnt/" + "models", "<GUEST_MODELS>")
    text = text.replace("junk" + "yard.sh", "<DROP>")
    text = text.replace("ag" + ".mrzk.io", "<MAIL>")
    return text

pairs = []
for src in sorted(raw.iterdir()):
    if src.is_file() and src.name != "finalize.log":
        pairs.append((src, out / src.name))
csv_paths = sorted({p for root in (out / "profile_trace", raw / "profile_trace") if root.exists() for p in root.rglob("*_kernel_trace.csv")})
for i, src in enumerate(csv_paths):
    name = "profile_kernel_trace.csv" if len(csv_paths) == 1 else "profile_kernel_trace_%d.csv" % i
    pairs.append((src, out / name))
for src, dst in pairs:
    dst.write_text(scrub(src.read_text(errors="replace")))
names = [dst.name for _src, dst in pairs]
lines = ["# ROUND 33/37 run manifest", "# Tracked-copy digests:"]
lines += ["%s  %s" % (md5(out / name), name) for name in sorted(names)]
lines += [
    "# Provenance (hashes only):",
    "probe_md5=%s" % md5(probe),
    "analyze_md5=%s" % md5(analyze),
    "wheel_so_md5=%s" % md5(so),
    "prompt_md5=%s" % md5(prompt),
    "profiler_md5=%s" % (md5(profiler) if Path(profiler).exists() else "missing"),
]
manifest = out / "MANIFEST.md"
manifest.write_text("\n".join(lines) + "\n")
patterns = [
    "/home/" + "and" + "ryo",
    "mar" + "zuki-",
    r"100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}",
    "and" + "ryo@",
    "ne" + "on" + "vm@",
    r"192\.168\.122\.",
    "/mnt/" + "models",
    "junk" + "yard.sh",
    "ag" + ".mrzk.io",
]
hits = []
broad = []
for path in [out / name for name in names] + [manifest]:
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if any(re.search(pattern, line) for pattern in patterns):
            hits.append(f"{path}:{number}:{line}")
        if re.search(r"/home/[A-Za-z0-9_.-]+", line):
            broad.append(f"{path}:{number}:{line}")
print("R33R37-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d" % (len(hits), len(broad)))
if hits or broad:
    print("\n".join(hits + broad))
    sys.exit(2)
print("R33R37-PATH-CLEAN 0 hits")
PY
finalize_rc=$?
echo "R33R37-FINALIZE-RC rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
