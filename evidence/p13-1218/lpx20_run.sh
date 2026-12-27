#!/bin/bash
# ROUND 20 runner: one graded-region process, no build, GPU lane lock held.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=$BASE/lpx20$ATTEMPT
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
TOOL=$REPO/evidence/p13-1218/lpx20.py
SO=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so
if [ "${DRY:-0}" = "1" ]; then
    echo "L20-DRY py=$PY tool=$TOOL out=$OUT repo=$REPO model=$MODEL_SRC"
    md5sum "$TOOL" 2>/dev/null | awk '{print "L20-DRY tool_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "L20-DRY wheel_so_md5", $1}'
    echo "L20-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "L20-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
LOG_RAW=$OUT/raw/lpx20_phi4-mini.log
echo "L20-START $(date -u +%H:%M:%S) attempt=$ATTEMPT pairs=5 output_tokens=8" > "$SESSION_RAW"
{
    echo "L20-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "L20-FLAGFILE-MD5 $(md5sum "$REPO/harness/f32_logits.py" | awk '{print $1}')"
    echo "L20-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
} >> "$SESSION_RAW"
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo "L20-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"
    exit 1
fi
timeout 900 "$PY" "$TOOL" phi4-mini "$MODEL_SRC" > "$LOG_RAW" 2>&1
rc=$?
flock -u 9
echo "L20-PROCESS-RC rc=$rc" >> "$SESSION_RAW"
grep -a '^B-L20-ARM-RC' "$LOG_RAW" >> "$SESSION_RAW" || true
echo "L20-DONE $(date -u +%H:%M:%S) rc=$rc" >> "$SESSION_RAW"
python3 - "$HOME" "$LOG_RAW" "$OUT/lpx20_phi4-mini.log" "$SESSION_RAW" "$OUT/session.log" <<'PY'
from pathlib import Path
import sys

home = sys.argv[1]
pairs = sys.argv[2:]
for i in range(0, len(pairs), 2):
    src, dst = pairs[i], pairs[i + 1]
    text = Path(src).read_text(errors="replace")
    Path(dst).write_text(text.replace(home, "<HOME>"))
PY
scrub_rc=$?
if [ "$scrub_rc" -ne 0 ]; then
    exit "$scrub_rc"
fi
{
    echo "# ROUND 20 run manifest"
    echo "# PRE-SCRUB raw digests (raw copies remain on the box):"
    (cd "$OUT/raw" && md5sum lpx20_phi4-mini.log session.log)
    echo "# POST-SCRUB tracked-copy digests:"
    (cd "$OUT" && md5sum lpx20_phi4-mini.log session.log)
    echo "# Provenance (hashes only):"
    echo "tool_md5=$(md5sum "$TOOL" | awk '{print $1}')"
    echo "flagfile_md5=$(md5sum "$REPO/harness/f32_logits.py" | awk '{print $1}')"
    echo "wheel_so_md5=$(md5sum "$SO" | awk '{print $1}')"
} > "$OUT/MANIFEST.md"
python3 - "$OUT/lpx20_phi4-mini.log" "$OUT/session.log" "$OUT/MANIFEST.md" <<'PY'
from pathlib import Path
import re
import sys

patterns = [
    "/home/" + "and" + "ryo",
    "mar" + "zuki-",
    r"100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}",
    "and" + "ryo@",
    "ne" + "on" + "vm@",
    r"192\.168\.122\.",
    "/mnt/" + "models",
    "junk" + "yard.sh",
]
hits = []
for name in sys.argv[1:]:
    for number, line in enumerate(Path(name).read_text(errors="replace").splitlines(), 1):
        if any(re.search(pattern, line) for pattern in patterns):
            hits.append(f"{name}:{number}:{line}")
broad_home = r"/home/[A-Za-z0-9_.-]+"
broad_hits = []
for name in sys.argv[1:]:
    for number, line in enumerate(Path(name).read_text(errors="replace").splitlines(), 1):
        if re.search(broad_home, line):
            broad_hits.append(f"{name}:{number}:{line}")
print("L20-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d" % (len(hits), len(broad_hits)))
if hits or broad_hits:
    print("\n".join(hits + broad_hits))
    sys.exit(2)
print("L20-PATH-CLEAN 0 hits")
PY
scan_rc=$?
if [ "$scan_rc" -ne 0 ]; then
    exit "$scan_rc"
fi
exit "$rc"
