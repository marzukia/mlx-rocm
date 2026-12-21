#!/bin/bash
set -u
REPO=<HOME>/r162-window
VENV=<HOME>/r174-build-attempt2/venv
OUT=<HOME>/r9-build-attempt2
HEAD=d076f2fd0a7814a67397eb2fc940fdcf9d534913
export TMPDIR=/var/tmp
cd "$REPO" || exit 1
git fetch origin candidate/r116-retile || exit 1
git checkout --detach "$HEAD" || exit 1
if [ -n "$(git status --porcelain)" ]; then printf 'R9-BUILD-ABORT repo_not_clean\n'; exit 1; fi
mkdir -p "$OUT"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
printf 'R9-BUILD-START iso=%s head=%s git_status_porcelain=EMPTY\n' "$START_ISO" "$HEAD" | tee "$OUT/terminal.md"
CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout 120s <HOME>/.local/bin/uv pip install --python "$VENV/bin/python" --no-deps --reinstall "$REPO" >"$OUT/build.log" 2>&1
rc=$?
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
MD5=$(md5sum "$VENV/lib/python3.14/site-packages/mlx/lib/libmlx.so" | cut -d' ' -f1)
{
  printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$DONE_ISO" "$DONE_EPOCH"
  printf 'elapsed_s=%s\ngit_head=%s\ngit_status_porcelain=EMPTY\nbuild_rc=%s\nwheel_md5=%s\nvenv=%s\n' "$((DONE_EPOCH-START_EPOCH))" "$HEAD" "$rc" "$MD5" "$VENV"
} >"$OUT/build.env"
printf 'R9-BUILD-DONE iso=%s elapsed_s=%s build_rc=%s wheel_md5=%s\n' "$DONE_ISO" "$((DONE_EPOCH-START_EPOCH))" "$rc" "$MD5" | tee -a "$OUT/terminal.md"
exit "$rc"
