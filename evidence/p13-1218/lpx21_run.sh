#!/bin/bash
# ROUND 21 runner: CAP dot histogram + REFINSTR application wall pair.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=$BASE/lpx21$ATTEMPT
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
TOOL=$REPO/evidence/p13-1218/lpx21.py
SO=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so
RUNS=${RUNS-2}
if [ "${DRY:-0}" = "1" ]; then
    echo "L21-DRY py=$PY tool=$TOOL out=$OUT repo=$REPO model=$MODEL_SRC runs=$RUNS"
    md5sum "$TOOL" 2>/dev/null | awk '{print "L21-DRY tool_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "L21-DRY wheel_so_md5", $1}'
    echo "L21-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "L21-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
echo "L21-START $(date -u +%H:%M:%S) attempt=$ATTEMPT runs=$RUNS" > "$SESSION_RAW"
{
    echo "L21-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "L21-FLAGFILE-MD5 $(md5sum "$REPO/harness/f32_logits.py" | awk '{print $1}')"
    echo "L21-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
} >> "$SESSION_RAW"
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo "L21-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"
    exit 1
fi
overall=0
for RUN in $(seq 1 "$RUNS"); do
    CAPLOG=$OUT/raw/cap_run${RUN}.log
    R21OUT="$OUT" timeout 300 "$PY" "$TOOL" "$MODEL_SRC" CAP "$RUN" > "$CAPLOG" 2>&1
    rc=$?
    echo "L21-ARM run${RUN}-CAP rc=$rc" >> "$SESSION_RAW"
    grep -a '^B-CAP-DONE' "$CAPLOG" | head -2 >> "$SESSION_RAW" || true
    if [ "$rc" -ne 0 ]; then overall=1; fi
    REFINSTRLOG=$OUT/raw/refinstr_run${RUN}.log
    R21OUT="$OUT" R21CAPJSON="$OUT/raw/cap_run${RUN}.json" timeout 300 "$PY" "$TOOL" "$MODEL_SRC" REFINSTR "$RUN" > "$REFINSTRLOG" 2>&1
    rc=$?
    echo "L21-ARM run${RUN}-REFINSTR rc=$rc" >> "$SESSION_RAW"
    grep -aE '^B-WALL-PAIR|^B-OPS-EXPECTED|^B-COVERAGE|^B-READ|^B-21-DONE' "$REFINSTRLOG" | head -20 >> "$SESSION_RAW" || true
    if [ "$rc" -ne 0 ]; then overall=1; fi
done
flock -u 9
echo "L21-DONE $(date -u +%H:%M:%S) rc=$overall" >> "$SESSION_RAW"
python3 - "$HOME" "$OUT" <<'PY'
from pathlib import Path
import sys

home = sys.argv[1]
out = Path(sys.argv[2])
raw = out / "raw"
sources = sorted(raw.glob("*.log")) + sorted(raw.glob("*.json"))
for src in sources:
    dst = out / src.name
    dst.write_text(src.read_text(errors="replace").replace(home, "<HOME>"))
PY
scrub_rc=$?
if [ "$scrub_rc" -ne 0 ]; then overall=1; fi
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

raw_files = sorted(raw.glob("*.log")) + sorted(raw.glob("*.json"))
tracked_files = sorted(out.glob("*.log")) + sorted(out.glob("*.json"))
lines = [
    "# ROUND 21 run manifest",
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
print("L21-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d" % (len(hits), len(broad_hits)))
if hits or broad_hits:
    print("\n".join(hits + broad_hits))
    sys.exit(2)
print("L21-PATH-CLEAN 0 hits")
PY
scan_rc=$?
if [ "$scan_rc" -ne 0 ]; then overall=1; fi
exit "$overall"
