#!/bin/bash
# ROUND 23 runner: one warm session, five alternating application/reference pairs.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/lpx23$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
TOOL=$REPO/evidence/p13-1218/r23.py
SERVER=${SERVER-$HOME/llama.cpp/build-rocm/bin/llama-server}
GGUF=${GGUF-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=$REPO/harness/battery/identity_prompt.txt
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PORT=${PORT-59999}
CTX_SIZE=${CTX_SIZE-2048}
CACHE_RAM=${CACHE_RAM-512}
DCACHE_CAP=${DCACHE_CAP-2147483648}
if [ -z "${BOX_NAME:-}" ]; then
    echo "L23-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    echo "L23-DRY py=$PY tool=$TOOL out=$OUT repo=$REPO model=$MODEL_SRC"
    echo "L23-DRY server=$SERVER gguf=$GGUF port=$PORT ctx_size=$CTX_SIZE cache_ram_mib=$CACHE_RAM dcache_cap=$DCACHE_CAP"
    md5sum "$TOOL" 2>/dev/null | awk '{print "L23-DRY tool_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "L23-DRY wheel_so_md5", $1}'
    md5sum "$SERVER" 2>/dev/null | awk '{print "L23-DRY reference_server_md5", $1}'
    md5sum "$GGUF" 2>/dev/null | awk '{print "L23-DRY gguf_md5", $1}'
    echo "L23-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "L23-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw"
touch "$OUT/raw/lpx23_phi4-mini.log"
SESSION_RAW=$OUT/raw/session.log
LOG_RAW=$OUT/raw/lpx23_phi4-mini.log
REF_RAW=$OUT/raw/reference_server.log
echo "L23-START $(date -u +%H:%M:%S) attempt=$ATTEMPT pairs=5" > "$SESSION_RAW"
{
    echo "L23-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "L23-FLAGFILE-MD5 $(md5sum "$REPO/harness/f32_logits.py" | awk '{print $1}')"
    echo "L23-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "L23-REFERENCE-SERVER-MD5 $(md5sum "$SERVER" | awk '{print $1}')"
    echo "L23-GGUF-MD5 $(md5sum "$GGUF" | awk '{print $1}')"
    echo "L23-CONFIG ctx_size=$CTX_SIZE cache_ram_mib=$CACHE_RAM dcache_cap=$DCACHE_CAP"
    echo "L23-BOX-NAME-SOURCE environment"
    "$SERVER" --version 2>&1 | head -3
} >> "$SESSION_RAW"
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo "L23-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"
    exit 1
fi
LOCKED=1
SRVPID=""
cleanup() {
    if [ -n "$SRVPID" ]; then
        kill "$SRVPID" 2>/dev/null || true
        wait "$SRVPID" 2>/dev/null || true
        SRVPID=""
    fi
    if [ "${LOCKED:-0}" = "1" ]; then
        flock -u 9
        LOCKED=0
    fi
}
trap cleanup EXIT

export MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES="$DCACHE_CAP"
timeout 600 "$SERVER" -m "$GGUF" -ngl 99 -t 8 --port "$PORT" --ctx-size "$CTX_SIZE" -cram "$CACHE_RAM" -v > "$REF_RAW" 2>&1 &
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
    echo "L23-SERVER-ABORT no listening line; see reference_server.log" >> "$SESSION_RAW"
    rc=1
else
    timeout 300 "$PY" "$TOOL" "$MODEL_SRC" "http://127.0.0.1:$PORT" > "$LOG_RAW" 2>&1
    rc=$?
fi
cleanup
trap - EXIT
echo "L23-PROCESS-RC rc=$rc" >> "$SESSION_RAW"
grep -aE '^B-L23-(ENV|PROMPT|OUTPUT-GATE|GATE-FAIL|OUR-REP|REF-REP|SUMMARY|DONE|ERROR)' "$LOG_RAW" 2>/dev/null | head -80 >> "$SESSION_RAW" || true
echo "L23-DONE $(date -u +%H:%M:%S) rc=$rc" >> "$SESSION_RAW"

# Path and fleet-identifier scrub for tracked copies; raws remain on the box.
python3 - "$HOME" "$LOG_RAW" "$OUT/lpx23_phi4-mini.log" "$SESSION_RAW" "$OUT/session.log" "$REF_RAW" "$OUT/reference_server.log" <<'PY'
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

names = ["lpx23_phi4-mini.log", "session.log", "reference_server.log"]
lines = [
    "# ROUND 23 run manifest",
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
print("L23-LEAK-SCAN operator_six_hits=%d broad_home_hits=%d" % (len(hits), len(broad_hits)))
if hits or broad_hits:
    print("\n".join(hits + broad_hits))
    sys.exit(2)
print("L23-PATH-CLEAN 0 hits")
PY
scan_rc=$?
if [ "$scan_rc" -ne 0 ]; then rc=1; fi
exit "$rc"
