#!/bin/bash
set -u
W=${R159_SOURCE_DIR:-$HOME/r159-window}
A=${R159_ARTIFACT_DIR:-$HOME/r159-attempt2}
UV=$HOME/.local/bin/uv
BASE_PYTHON=/usr/bin/python3.14
BASE_SITE=$HOME/r62-attempt1/venv/lib/python3.14/site-packages
V=$A/venv
SITE=$V/lib/python3.14/site-packages
DEPS=$A/deps
EXPECTED_HEAD=${R159_EXPECTED_HEAD:?set R159_EXPECTED_HEAD to the intended source tip}
export TMPDIR=/var/tmp
mkdir -p "$A"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
fail() { log "R159-BUILD-ABORT $*"; exit 1; }
actual_head=$(git -C "$W" rev-parse HEAD) || fail 'candidate head unavailable'
[ "$actual_head" = "$EXPECTED_HEAD" ] || fail "head_mismatch actual=$actual_head expected=$EXPECTED_HEAD"
[ -z "$(git -C "$W" status --porcelain)" ] || fail 'candidate worktree not clean'
[ -x "$UV" ] || fail 'uv missing'
[ ! -e "$V" ] || fail 'fresh venv path already exists'
start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_epoch=$(date +%s)
printf 'start_iso=%s\nstart_epoch=%s\nhead=%s\nstatus=BUILD_STARTED\n' "$start_iso" "$start_epoch" "$actual_head" >"$A/build.env"
log "R159-BUILD-START iso=$start_iso epoch=$start_epoch head=$actual_head build_env=$A/build.env"
"$UV" venv --python "$BASE_PYTHON" "$V" >"$A/venv.log" 2>&1 || fail 'venv creation failed'
mkdir -p "$DEPS"
for item in "$BASE_SITE"/*; do
  [ -e "$item" ] || continue
  base=${item##*/}
  case "$base" in
    mlx|mlx-*.dist-info|__pycache__|*.pth) continue ;;
  esac
  ln -s "$item" "$DEPS/$base" || fail "dependency link failed: $base"
done
export PYTHONPATH="$SITE:$DEPS"
dist_info_list() {
  "$V/bin/python" -c "import importlib.metadata as md; rows=[]; [rows.append('{}=={} {}'.format(d.metadata.get('Name',''), d.version, d.locate_file(''))) for d in md.distributions() if (d.metadata.get('Name') or '').lower()=='mlx']; [print(row) for row in sorted(rows)]"
}
: >"$A/candidate-build.log"
printf 'R159-ENV venv=%s\n' "$V" | tee -a "$A/session.log" >>"$A/candidate-build.log"
dist_info_list >"$A/dist-info-before.txt"
log "R159-ENV-DIST-INFO before=$(tr '\n' ',' <"$A/dist-info-before.txt")"
before_count=$(wc -l <"$A/dist-info-before.txt")
if [ "$before_count" -gt 1 ]; then fail "ENV_DIRTY before_install_count=$before_count"; fi
BUILD_CAP=420
CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm'
RESOLVED_BUILD_COMMAND="CMAKE_ARGS='$CMAKE_ARGS' timeout ${BUILD_CAP}s $UV pip install --python $V/bin/python --no-deps --reinstall $W"
log "R159-BUILD-CAP cap_s=$BUILD_CAP derived from recorded build durations, cold 180-300 s, warm 56-76 s"
log "R159-BUILD-LAUNCH cache_mode=warm command=$RESOLVED_BUILD_COMMAND"
(
  cd "$W" || exit 1
  CMAKE_ARGS="$CMAKE_ARGS" timeout "$BUILD_CAP" "$UV" pip install --python "$V/bin/python" --no-deps --reinstall "$W"
) >>"$A/candidate-build.log" 2>&1
build_rc=$?
dist_info_list >"$A/dist-info-after.txt"
after_count=$(wc -l <"$A/dist-info-after.txt")
log "R159-ENV-DIST-INFO after=$(tr '\n' ',' <"$A/dist-info-after.txt")"
if [ "$build_rc" -eq 0 ] && [ "$after_count" -ne 1 ]; then
  build_rc=90
  log "R159-ENV-DIRTY after_install_count=$after_count"
fi
so=$(find "$V" -path '*/site-packages/mlx/lib/libmlx.so' -print -quit 2>/dev/null)
wheel_md5=UNAVAILABLE
wheel_version=UNAVAILABLE
if [ -n "$so" ] && [ -f "$so" ]; then
  wheel_md5=$(md5sum "$so" | cut -d' ' -f1)
  wheel_version=$("$V/bin/python" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))' 2>/dev/null || printf 'UNAVAILABLE')
else
  [ "$build_rc" -ne 0 ] || build_rc=8
fi
done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
done_epoch=$(date +%s)
elapsed_s=$((done_epoch - start_epoch))
{
  printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$start_iso" "$start_epoch" "$done_iso" "$done_epoch"
  printf 'elapsed_s=%s\nso_md5=%s\nlibrary_md5=%s\nwheel_version=%s\nhead=%s\nbuild_rc=%s\nrc=%s\nvenv=%s\nstatus=BUILD_DONE\n' "$elapsed_s" "$wheel_md5" "$wheel_md5" "$wheel_version" "$actual_head" "$build_rc" "$build_rc" "$V"
} >"$A/build.env"
log "R159-BUILD-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed_s library_md5=$wheel_md5 rc=$build_rc"
if [ "$build_rc" -ne 0 ]; then exit "$build_rc"; fi
printf '%s\n' "$wheel_version" >"$A/wheel.version"
printf '%s\n' "$wheel_md5" >"$A/wheel.so.md5"
printf '%s\n' "$actual_head" >"$A/candidate.head"
exit 0
