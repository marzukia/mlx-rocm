#!/bin/bash
# ROUND 24: plain and rocprofv3-profiled 978-token application-call arms.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r24a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
TOOL=$REPO/evidence/p13-1218/r24_probe.py
ANALYZE=$REPO/evidence/p13-1218/r24_analyze.py
PROFILER=${PROFILER:?PROFILER must come from the environment}
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
FLAGFILE=$REPO/harness/f32_logits.py
if [ -z "${BOX_NAME:-}" ]; then
    echo "R24-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    echo "R24-DRY py=$PY tool=$TOOL analyze=$ANALYZE out=$OUT repo=$REPO model=$MODEL_SRC overrides=none"
    echo "R24-DRY profiler=$PROFILER"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R24-DRY tool_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R24-DRY analyze_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R24-DRY wheel_so_md5", $1}'
    "$PROFILER" --version 2>&1 | head -12
    echo "R24-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R24-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw" "$OUT/profile_trace"
touch "$OUT/raw/plain.log" "$OUT/raw/profile.log" "$OUT/raw/analysis.log"
SESSION_RAW=$OUT/raw/session.log
echo "R24-START $(date -u +%H:%M:%S) attempt=$ATTEMPT arms=plain,profile" > "$SESSION_RAW"
{
    echo "R24-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "R24-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R24-FLAGFILE-MD5 $(md5sum "$FLAGFILE" | awk '{print $1}')"
    echo "R24-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R24-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "R24-PROFILER path=$PROFILER"
    echo "R24-CONFIG overrides=none box_name_source=environment clock=monotonic_ns"
    echo "R24-PROFILER-BANNER"
    "$PROFILER" --version 2>&1 | head -20
} >> "$SESSION_RAW"
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo "R24-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"
    exit 1
fi
LOCKED=1
cleanup() {
    if [ "${LOCKED:-0}" = "1" ]; then
        flock -u 9
        LOCKED=0
    fi
}
trap cleanup EXIT
rc=0
timeout 300 "$PY" "$TOOL" plain "$MODEL_SRC" "$OUT/raw" > "$OUT/raw/plain.log" 2>&1
rc=$?
echo "R24-ARM plain rc=$rc" >> "$SESSION_RAW"
if [ "$rc" -eq 0 ]; then
    timeout 600 "$PROFILER" --kernel-trace -d "$OUT/profile_trace" -f csv -- "$PY" "$TOOL" profile "$MODEL_SRC" "$OUT/raw" > "$OUT/raw/profile.log" 2>&1
    rc=$?
    echo "R24-ARM profile rc=$rc" >> "$SESSION_RAW"
else
    echo "R24-ARM profile skipped plain_rc=$rc" >> "$SESSION_RAW"
fi
echo "R24-ARMS-DONE $(date -u +%H:%M:%S) rc=$rc" >> "$SESSION_RAW"
if [ "$rc" -eq 0 ]; then
    export R24_TOOL="$TOOL" R24_ANALYZE="$ANALYZE" R24_FLAGFILE="$FLAGFILE" R24_SO="$SO" R24_PROFILER="$PROFILER" R24_PROMPT="$PROMPT"
    python3 "$ANALYZE" "$OUT/raw" > "$OUT/raw/analysis.log" 2>&1
    rc=$?
    echo "R24-ANALYZE rc=$rc" >> "$SESSION_RAW"
else
    echo "R24-ANALYZE skipped arm_rc=$rc" >> "$SESSION_RAW"
fi
if [ ! -s "$OUT/raw/analysis.json" ]; then
    printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$rc" > "$OUT/raw/analysis.json"
fi
if [ ! -s "$OUT/raw/terminal.md" ]; then
    printf '# ROUND 24 terminal\n\nRun failed rc=%d; see session.log and the arm logs. No partition published.\n' "$rc" > "$OUT/raw/terminal.md"
fi
echo "R24-DONE $(date -u +%H:%M:%S) rc=$rc" >> "$SESSION_RAW"
python3 - "$OUT" "$HOME" "$BOX_NAME" "$TOOL" "$ANALYZE" "$FLAGFILE" "$SO" "$PROFILER" "$PROMPT" <<'PY' > "$OUT/raw/finalize.log" 2>&1
from pathlib import Path
import hashlib
import os
import re
import sys

out = Path(sys.argv[1])
home, box = sys.argv[2:4]
tool, analyze, flagfile, so, profiler, prompt = sys.argv[4:]
raw = out / "raw"

def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

pairs = []
for name in ("plain.log", "profile.log", "plain.json", "profile.json", "analysis.json", "analysis.log", "session.log", "terminal.md"):
    src = raw / name
    if src.exists():
        pairs.append((src, out / name))
csv_paths = sorted(
    {path for root in (out / "profile_trace", raw / "profile_trace") for path in root.rglob("*_kernel_trace.csv")}
)
for i, src in enumerate(csv_paths):
    name = "profile_kernel_trace.csv" if len(csv_paths) == 1 else "profile_kernel_trace_%d.csv" % i
    pairs.append((src, out / name))
for src, dst in pairs:
    text = src.read_text(errors="replace")
    text = text.replace(home, "<HOME>")
    text = text.replace(box, "<BOX>")
    text = re.sub(r"100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}", "<TAILNET>", text)
    text = re.sub(r"192\.168\.122\.[0-9]{1,3}", "<LAN>", text)
    text = text.replace("and" + "ryo@", "<OPERATOR>@")
    text = text.replace("and" + "ryo", "<OPERATOR>")
    text = text.replace("ne" + "on" + "vm@", "<GUEST>@")
    text = text.replace("/mnt/" + "models", "<GUEST_MODELS>")
    text = text.replace("junk" + "yard.sh", "<DROP>")
    text = text.replace("ag" + ".mrzk.io", "<MAIL>")
    dst.write_text(text)
names = [dst.name for _src, dst in pairs]
lines = [
    "# ROUND 24 attempt %s run manifest" % os.environ.get("ATTEMPT", "1"),
    "# Tracked-copy digests:",
]
lines += ["%s  %s" % (md5(out / name), name) for name in sorted(names)]
lines += [
    "# Provenance (hashes only):",
    "tool_md5=%s" % md5(tool),
    "analyze_md5=%s" % md5(analyze),
    "flagfile_md5=%s" % md5(flagfile),
    "wheel_so_md5=%s" % md5(so),
    "profiler_md5=%s" % md5(profiler),
    "prompt_md5=%s" % md5(prompt),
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
for path in [out / name for name in names] + [manifest]:
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if any(re.search(pattern, line) for pattern in patterns):
            hits.append(f"{path}:{number}:{line}")
broad_home = r"/home/[A-Za-z0-9_.-]+"
broad_hits = []
for path in [out / name for name in names] + [manifest]:
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if re.search(broad_home, line):
            broad_hits.append(f"{path}:{number}:{line}")
print("R24-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d" % (len(hits), len(broad_hits)))
if hits or broad_hits:
    print("\n".join(hits + broad_hits))
    sys.exit(2)
print("R24-PATH-CLEAN 0 hits")
PY
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then rc=1; fi
cleanup
trap - EXIT
exit "$rc"
