#!/bin/bash
# ROUND 26: CPU shape extraction followed by one standalone GEMM replay.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r26a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
EXTRACT=$REPO/evidence/p13-1218/r26_extract.py
REPLAY=$REPO/evidence/p13-1218/r26_replay.py
ANALYZE=$REPO/evidence/p13-1218/r26_analyze.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
SHAPE_SOURCE=$REPO/evidence/p13-1218/r25a1/L32.log
if [ -z "${BOX_NAME:-}" ]; then
    echo "R26-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    echo "R26-DRY py=$PY extract=$EXTRACT replay=$REPLAY analyze=$ANALYZE out=$OUT repo=$REPO shape_source=$SHAPE_SOURCE"
    md5sum "$EXTRACT" 2>/dev/null | awk '{print "R26-DRY extract_md5", $1}'
    md5sum "$REPLAY" 2>/dev/null | awk '{print "R26-DRY replay_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R26-DRY analyze_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R26-DRY wheel_so_md5", $1}'
    echo "R26-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R26-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw"
touch "$OUT/raw/extract.log" "$OUT/raw/replay.log" "$OUT/raw/analysis.log"
SESSION_RAW=$OUT/raw/session.log
echo "R26-START $(date -u +%H:%M:%S) attempt=$ATTEMPT cpu_extract=1 gpu_replay=1" > "$SESSION_RAW"
{
    echo "R26-EXTRACT-MD5 $(md5sum "$EXTRACT" | awk '{print $1}')"
    echo "R26-REPLAY-MD5 $(md5sum "$REPLAY" | awk '{print $1}')"
    echo "R26-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R26-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R26-SHAPE-SOURCE-MD5 $(md5sum "$SHAPE_SOURCE" | awk '{print $1}')"
    echo "R26-CONFIG overrides=none box_name_source=environment"
} >> "$SESSION_RAW"
run_rc=0
python3 "$EXTRACT" "$SHAPE_SOURCE" "$OUT/raw/shape_list.json" > "$OUT/raw/extract.log" 2>&1
extract_rc=$?
echo "R26-EXTRACT rc=$extract_rc" >> "$SESSION_RAW"
if [ "$extract_rc" -ne 0 ]; then run_rc=1; fi
if [ "$extract_rc" -eq 0 ]; then
    grep -a '^R26-' "$OUT/raw/extract.log" >> "$SESSION_RAW" || true
fi
LOCKED=0
cleanup() {
    if [ "${LOCKED:-0}" = "1" ]; then
        flock -u 9
        LOCKED=0
    fi
}
trap cleanup EXIT
if [ "$run_rc" -eq 0 ]; then
    cd "$REPO" || exit 1
    exec 9>"$HOME/gpu.lock.1"
    if ! flock -n 9; then
        echo "R26-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"
        exit 1
    fi
    LOCKED=1
    timeout 300 "$PY" "$REPLAY" "$OUT/raw/shape_list.json" "$OUT/raw" > "$OUT/raw/replay.log" 2>&1
    replay_rc=$?
    echo "R26-REPLAY rc=$replay_rc" >> "$SESSION_RAW"
    if [ "$replay_rc" -ne 0 ]; then run_rc=1; fi
else
    echo "R26-REPLAY skipped extract_rc=$extract_rc" >> "$SESSION_RAW"
fi
echo "R26-ARMS-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
if [ "$run_rc" -eq 0 ]; then
    export R26_EXTRACT="$EXTRACT" R26_REPLAY="$REPLAY" R26_ANALYZE="$ANALYZE" R26_SO="$SO"
    python3 "$ANALYZE" "$OUT/raw" "$OUT/raw/replay.log" > "$OUT/raw/analysis.log" 2>&1
    analysis_rc=$?
    if [ "$analysis_rc" -ne 0 ]; then run_rc=1; fi
    echo "R26-ANALYZE rc=$analysis_rc" >> "$SESSION_RAW"
else
    echo "R26-ANALYZE skipped run_rc=$run_rc" >> "$SESSION_RAW"
fi
if [ ! -s "$OUT/raw/analysis.json" ]; then
    printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$run_rc" > "$OUT/raw/analysis.json"
fi
if [ ! -s "$OUT/raw/terminal.md" ]; then
    printf '# ROUND 26 terminal\n\nRun failed rc=%d; see session.log and the arm logs. No read published.\n' "$run_rc" > "$OUT/raw/terminal.md"
fi
echo "R26-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 - "$OUT" "$HOME" "$BOX_NAME" "$EXTRACT" "$REPLAY" "$ANALYZE" "$SO" "$SHAPE_SOURCE" <<'PY' > "$OUT/raw/finalize.log" 2>&1
from pathlib import Path
import hashlib
import json
import os
import re
import sys

out = Path(sys.argv[1])
home, box = sys.argv[2:4]
extract, replay, analyze, so, shape_source = sys.argv[4:]
raw = out / "raw"

def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

names = ["shape_list.json", "extract.log", "replay.log", "replay.json", "analysis.log", "analysis.json", "session.log", "terminal.md"]
pairs = [(raw / name, out / name) for name in names if (raw / name).exists()]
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
tracked_names = [dst.name for _src, dst in pairs]
lines = [
    "# ROUND 26 attempt %s run manifest" % os.environ.get("ATTEMPT", "1"),
    "# Tracked-copy digests:",
]
lines += ["%s  %s" % (md5(out / name), name) for name in sorted(tracked_names)]
shape_path = raw / "shape_list.json"
if shape_path.exists():
    shape = json.loads(shape_path.read_text())
    lines.append("shape_list_digest_sha256=%s" % shape["shape_list_digest_sha256"])
lines += [
    "# Provenance (hashes only):",
    "extract_md5=%s" % md5(extract),
    "replay_md5=%s" % md5(replay),
    "analyze_md5=%s" % md5(analyze),
    "wheel_so_md5=%s" % md5(so),
    "shape_source_md5=%s" % md5(shape_source),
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
for path in [out / name for name in tracked_names] + [manifest]:
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if any(re.search(pattern, line) for pattern in patterns):
            hits.append(f"{path}:{number}:{line}")
broad_home = r"/home/[A-Za-z0-9_.-]+"
broad_hits = []
for path in [out / name for name in tracked_names] + [manifest]:
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if re.search(broad_home, line):
            broad_hits.append(f"{path}:{number}:{line}")
print("R26-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d" % (len(hits), len(broad_hits)))
if hits or broad_hits:
    print("\n".join(hits + broad_hits))
    sys.exit(2)
print("R26-PATH-CLEAN 0 hits")
PY
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
