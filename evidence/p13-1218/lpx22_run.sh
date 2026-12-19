#!/bin/bash
# ROUND 22 runner: ten uninstrumented application prompt calls, one process.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=$BASE/lpx22$ATTEMPT
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
TOOL=$REPO/evidence/p13-1218/lpx22.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
if [ "${DRY:-0}" = "1" ]; then
    echo "L22-DRY py=$PY tool=$TOOL out=$OUT repo=$REPO model=$MODEL_SRC"
    md5sum "$TOOL" 2>/dev/null | awk '{print "L22-DRY tool_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "L22-DRY wheel_so_md5", $1}'
    echo "L22-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "L22-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
LOG_RAW=$OUT/raw/lpx22_phi4-mini.log
echo "L22-START $(date -u +%H:%M:%S) attempt=$ATTEMPT reps=10" > "$SESSION_RAW"
{
    echo "L22-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "L22-FLAGFILE-MD5 $(md5sum "$REPO/harness/f32_logits.py" | awk '{print $1}')"
    echo "L22-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
} >> "$SESSION_RAW"
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo "L22-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"
    exit 1
fi
timeout 300 "$PY" "$TOOL" "$MODEL_SRC" > "$LOG_RAW" 2>&1
rc=$?
flock -u 9
echo "L22-PROCESS-RC rc=$rc" >> "$SESSION_RAW"
grep -aE '^B-L22-(ENV|STEADY|READ|DONE)' "$LOG_RAW" | head -20 >> "$SESSION_RAW" || true
echo "L22-DONE $(date -u +%H:%M:%S) rc=$rc" >> "$SESSION_RAW"
python3 - "$HOME" "$LOG_RAW" "$OUT/lpx22_phi4-mini.log" "$SESSION_RAW" "$OUT/session.log" <<'PY'
from pathlib import Path
import sys

home = sys.argv[1]
pairs = sys.argv[2:]
for i in range(0, len(pairs), 2):
    src, dst = pairs[i], pairs[i + 1]
    Path(dst).write_text(Path(src).read_text(errors="replace").replace(home, "<HOME>"))
PY
scrub_rc=$?
if [ "$scrub_rc" -ne 0 ]; then rc=1; fi
python3 - "$OUT" "$TOOL" "$REPO/harness/f32_logits.py" "$SO" <<'PY'
from pathlib import Path
import hashlib
import re
import sys

out = Path(sys.argv[1])
tool, flagfile, so = sys.argv[2:]
raw = out / "raw"

def md5(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

raw_files = [raw / "lpx22_phi4-mini.log", raw / "session.log"]
tracked_files = [out / "lpx22_phi4-mini.log", out / "session.log"]
lines = [
    "# ROUND 22 run manifest",
    "# PRE-SCRUB raw digests (raw copies remain on the box):",
]
lines += [f"{md5(path)}  raw/{path.name}" for path in raw_files]
lines.append("# POST-SCRUB tracked-copy digests:")
lines += [f"{md5(path)}  {path.name}" for path in tracked_files]
lines += [
    "# Provenance (hashes only):",
    f"tool_md5={md5(Path(tool))}",
    f"flagfile_md5={md5(Path(flagfile))}",
    f"wheel_so_md5={md5(Path(so))}",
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
]
hits = []
for path in tracked_files + [manifest]:
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if any(re.search(pattern, line) for pattern in patterns):
            hits.append(f"{path}:{number}:{line}")
broad_home = r"/home/[A-Za-z0-9_.-]+"
broad_hits = []
for path in tracked_files + [manifest]:
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if re.search(broad_home, line):
            broad_hits.append(f"{path}:{number}:{line}")
print("L22-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d" % (len(hits), len(broad_hits)))
if hits or broad_hits:
    print("\n".join(hits + broad_hits))
    sys.exit(2)
print("L22-PATH-CLEAN 0 hits")
PY
scan_rc=$?
if [ "$scan_rc" -ne 0 ]; then rc=1; fi
exit "$rc"
