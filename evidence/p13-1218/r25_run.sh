#!/bin/bash
# ROUND 25: four real-depth Phi3 arms, five timed reps each.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r25a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
TOOL=$REPO/evidence/p13-1218/r25_probe.py
ANALYZE=$REPO/evidence/p13-1218/r25_analyze.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
FLAGFILE=$REPO/harness/f32_logits.py
if [ -z "${BOX_NAME:-}" ]; then
    echo "R25-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    echo "R25-DRY py=$PY tool=$TOOL analyze=$ANALYZE out=$OUT repo=$REPO model=$MODEL_SRC overrides=none"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R25-DRY tool_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R25-DRY analyze_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R25-DRY wheel_so_md5", $1}'
    echo "R25-DRY arms=L32,L16,L8,L1 reps=5"
    echo "R25-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R25-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw"
touch "$OUT/raw/analysis.log"
SESSION_RAW=$OUT/raw/session.log
echo "R25-START $(date -u +%H:%M:%S) attempt=$ATTEMPT arms=L32,L16,L8,L1 reps=5" > "$SESSION_RAW"
{
    echo "R25-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "R25-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R25-FLAGFILE-MD5 $(md5sum "$FLAGFILE" | awk '{print $1}')"
    echo "R25-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R25-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "R25-CONFIG overrides=none box_name_source=environment"
} >> "$SESSION_RAW"
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo "R25-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"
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
run_rc=0
for L in 32 16 8 1; do
    timeout 300 "$PY" "$TOOL" "$L" "$MODEL_SRC" "$OUT/raw" > "$OUT/raw/L$L.log" 2>&1
    arm_rc=$?
    echo "R25-ARM L=$L rc=$arm_rc" >> "$SESSION_RAW"
    if [ "$arm_rc" -ne 0 ]; then run_rc=1; fi
done
echo "R25-ARMS-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
export R25_TOOL="$TOOL" R25_ANALYZE="$ANALYZE" R25_FLAGFILE="$FLAGFILE" R25_SO="$SO" R25_PROMPT="$PROMPT"
python3 "$ANALYZE" "$OUT/raw" > "$OUT/raw/analysis.log" 2>&1
analysis_rc=$?
if [ "$analysis_rc" -ne 0 ]; then run_rc=1; fi
echo "R25-ANALYZE rc=$analysis_rc" >> "$SESSION_RAW"
if [ ! -s "$OUT/raw/fit.json" ]; then
    printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$run_rc" > "$OUT/raw/fit.json"
fi
if [ ! -s "$OUT/raw/terminal.md" ]; then
    printf '# ROUND 25 terminal\n\nRun failed rc=%d; see session.log and the arm logs. No fit published.\n' "$run_rc" > "$OUT/raw/terminal.md"
fi
echo "R25-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 - "$OUT" "$HOME" "$BOX_NAME" "$TOOL" "$ANALYZE" "$FLAGFILE" "$SO" "$PROMPT" <<'PY' > "$OUT/raw/finalize.log" 2>&1
from pathlib import Path
import hashlib
import os
import re
import sys

out = Path(sys.argv[1])
home, box = sys.argv[2:4]
tool, analyze, flagfile, so, prompt = sys.argv[4:]
raw = out / "raw"

def md5(path):
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

names = []
for L in (32, 16, 8, 1):
    names += ["L%d.log" % L, "L%d.json" % L]
names += ["analysis.log", "fit.json", "session.log", "terminal.md"]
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
    "# ROUND 25 attempt %s run manifest" % os.environ.get("ATTEMPT", "1"),
    "# Tracked-copy digests:",
]
lines += ["%s  %s" % (md5(out / name), name) for name in sorted(tracked_names)]
lines += [
    "# Provenance (hashes only):",
    "tool_md5=%s" % md5(tool),
    "analyze_md5=%s" % md5(analyze),
    "flagfile_md5=%s" % md5(flagfile),
    "wheel_so_md5=%s" % md5(so),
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
print("R25-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d" % (len(hits), len(broad_hits)))
if hits or broad_hits:
    print("\n".join(hits + broad_hits))
    sys.exit(2)
print("R25-PATH-CLEAN 0 hits")
PY
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
