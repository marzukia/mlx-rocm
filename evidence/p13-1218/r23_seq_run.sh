#!/bin/bash
# ROUND 23 attempt 4: sequential reference then application phases.
set -u
ATTEMPT=${ATTEMPT-4}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/lpx23_seq$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
TOOL=$REPO/evidence/p13-1218/r23_seq.py
VRAM_POLL=$REPO/evidence/p13-1218/r23_vram_poll.py
SERVER=${SERVER-$HOME/llama.cpp/build-rocm/bin/llama-server}
GGUF=${GGUF-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PORT=${PORT-59999}
if [ -z "${BOX_NAME:-}" ]; then
    echo "L23S-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    echo "L23S-DRY py=$PY tool=$TOOL out=$OUT repo=$REPO model=$MODEL_SRC overrides=none"
    echo "L23S-DRY server=$SERVER gguf=$GGUF port=$PORT"
    md5sum "$TOOL" 2>/dev/null | awk '{print "L23S-DRY tool_md5", $1}'
    md5sum "$VRAM_POLL" 2>/dev/null | awk '{print "L23S-DRY vram_poll_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "L23S-DRY wheel_so_md5", $1}'
    md5sum "$SERVER" 2>/dev/null | awk '{print "L23S-DRY reference_server_md5", $1}'
    md5sum "$GGUF" 2>/dev/null | awk '{print "L23S-DRY gguf_md5", $1}'
    echo "L23S-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "L23S-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw"
REF_CLIENT_RAW=$OUT/raw/reference_client.log
REF_RAW=$OUT/raw/reference_server.log
OUR_RAW=$OUT/raw/our.log
SESSION_RAW=$OUT/raw/session.log
touch "$REF_CLIENT_RAW" "$REF_RAW" "$OUR_RAW"
echo "L23S-START $(date -u +%H:%M:%S) attempt=$ATTEMPT phases=R,O" > "$SESSION_RAW"
{
    echo "L23S-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "L23S-FLAGFILE-MD5 $(md5sum "$REPO/harness/f32_logits.py" | awk '{print $1}')"
    echo "L23S-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "L23S-REFERENCE-SERVER-MD5 $(md5sum "$SERVER" | awk '{print $1}')"
    echo "L23S-GGUF-MD5 $(md5sum "$GGUF" | awk '{print $1}')"
    echo "L23S-CONFIG overrides=none box_name_source=environment"
    "$SERVER" --version 2>&1 | head -3
} >> "$SESSION_RAW"
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo "L23S-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"
    exit 1
fi
LOCKED=1
SRVPID=""
stop_server() {
    if [ -n "$SRVPID" ]; then
        kill "$SRVPID" 2>/dev/null || true
        wait "$SRVPID" 2>/dev/null || true
        SRVPID=""
    fi
}
cleanup() {
    stop_server
    if [ "${LOCKED:-0}" = "1" ]; then
        flock -u 9
        LOCKED=0
    fi
}
trap cleanup EXIT
vram_print() {
    local phase=$1 total used
    total=$(cat /sys/class/drm/card0/device/mem_info_vram_total)
    used=$(cat /sys/class/drm/card0/device/mem_info_vram_used)
    VRAM_FREE=$((total-used))
    echo "L23S-VRAM phase=$phase total=$total used=$used free=$VRAM_FREE" >> "$SESSION_RAW"
}

# PHASE R: default reference server, exact token IDs, then stop it.
timeout 600 "$SERVER" -m "$GGUF" -ngl 99 -t 8 --port "$PORT" -v > "$REF_RAW" 2>&1 &
SRVPID=$!
ready=0
for i in $(seq 1 90); do
    if grep -q "listening on" "$REF_RAW" 2>/dev/null; then
        ready=1
        break
    fi
    if ! kill -0 "$SRVPID" 2>/dev/null; then
        break
    fi
    sleep 2
done
rc=0
if [ "$ready" != "1" ]; then
    echo "L23S-SERVER-ABORT no listening line" >> "$SESSION_RAW"
    rc=1
else
    timeout 300 "$PY" "$TOOL" R "$MODEL_SRC" "http://127.0.0.1:$PORT" > "$REF_CLIENT_RAW" 2>&1
    rc=$?
fi
vram_print before_stop
PRE_STOP_FREE=$VRAM_FREE
stop_server
POLL_MAX="${POLL_MAX-50}" POLL_INTERVAL="${POLL_INTERVAL-0.2}" \
    python3 "$VRAM_POLL" /sys/class/drm/card0/device/mem_info_vram_total /sys/class/drm/card0/device/mem_info_vram_used after_reference "$PRE_STOP_FREE" >> "$SESSION_RAW" 2>&1
vram_rc=$?
if [ "$vram_rc" -ne 0 ]; then rc=1; fi
if [ "$rc" -eq 0 ]; then
    unset MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_LAST_POS_DEBUG
    POLL_MAX="${POLL_MAX-50}" POLL_INTERVAL="${POLL_INTERVAL-0.2}" \
        python3 "$VRAM_POLL" /sys/class/drm/card0/device/mem_info_vram_total /sys/class/drm/card0/device/mem_info_vram_used before_our_phase "$PRE_STOP_FREE" >> "$SESSION_RAW" 2>&1
    vram_rc=$?
    if [ "$vram_rc" -ne 0 ]; then rc=1; fi
fi
if [ "$rc" -eq 0 ]; then
    timeout 300 "$PY" "$TOOL" O "$MODEL_SRC" > "$OUR_RAW" 2>&1
    rc=$?
else
    echo "L23S-PHASE-O-SKIP reference or VRAM phase rc=$rc" >> "$SESSION_RAW"
fi
cleanup
trap - EXIT
echo "L23S-PROCESS-RC rc=$rc" >> "$SESSION_RAW"
grep -aE '^B-L23S-(R-|O-|ERROR)' "$REF_CLIENT_RAW" "$OUR_RAW" 2>/dev/null | head -120 >> "$SESSION_RAW" || true
echo "L23S-DONE $(date -u +%H:%M:%S) rc=$rc" >> "$SESSION_RAW"

# Path and fleet-identifier scrub for tracked copies; raws remain on the box.
python3 - "$HOME" "$REF_CLIENT_RAW" "$OUT/reference_client.log" "$REF_RAW" "$OUT/reference_server.log" "$OUR_RAW" "$OUT/our.log" "$SESSION_RAW" "$OUT/session.log" <<'PY'
from pathlib import Path
import os
import re
import sys

home = sys.argv[1]
pairs = sys.argv[2:]
for i in range(0, len(pairs), 2):
    src, dst = pairs[i], pairs[i + 1]
    text = Path(src).read_text(errors="replace")
    text = text.replace(home, "<HOME>")
    text = text.replace(os.environ["BOX_NAME"], "<BOX>")
    text = re.sub(r"100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}", "<TAILNET>", text)
    text = re.sub(r"192\.168\.122\.[0-9]{1,3}", "<LAN>", text)
    text = text.replace("and" + "ryo@", "<OPERATOR>@")
    text = text.replace("and" + "ryo", "<OPERATOR>")
    text = text.replace("junk" + "yard.sh", "<DROP>")
    Path(dst).write_text(text)
PY
scrub_rc=$?
if [ "$scrub_rc" -ne 0 ]; then rc=1; fi

python3 - "$OUT" "$TOOL" "$REPO/harness/f32_logits.py" "$SO" "$SERVER" "$GGUF" <<'PY'
from pathlib import Path
import hashlib
import re
import sys

out = Path(sys.argv[1])
tool, flagfile, so, server, gguf = sys.argv[2:]
raw = out / "raw"

def md5(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

names = ["reference_client.log", "reference_server.log", "our.log", "session.log"]
lines = [
    "# ROUND 23 attempt 4 sequential run manifest",
    "# PRE-SCRUB raw digests (raw copies remain on the box):",
]
lines += [f"{md5(raw / name)}  raw/{name}" for name in names]
lines.append("# POST-SCRUB tracked-copy digests:")
lines += [f"{md5(out / name)}  {name}" for name in names]
lines += [
    "# Provenance (hashes only):",
    f"tool_md5={md5(Path(tool))}",
    f"flagfile_md5={md5(Path(flagfile))}",
    f"wheel_so_md5={md5(Path(so))}",
    f"reference_server_md5={md5(Path(server))}",
    f"gguf_md5={md5(Path(gguf))}",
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
print("L23S-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d" % (len(hits), len(broad_hits)))
if hits or broad_hits:
    print("\n".join(hits + broad_hits))
    sys.exit(2)
print("L23S-PATH-CLEAN 0 hits")
PY
scan_rc=$?
if [ "$scan_rc" -ne 0 ]; then rc=1; fi
exit "$rc"
