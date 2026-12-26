#!/usr/bin/env bash
# Dry-path harness: stub uv + logging venv python + fake site-packages.
set -euo pipefail
D=/tmp/rev4476/dry
rm -rf "$D/uv" "$D/venv"
mkdir -p "$D/log" "$D/venv/bin"
SP="$D/venv/lib/python3.14/site-packages"
mkdir -p "$SP/mlx_lm" "$SP/mlx-0.29.0.dist-info"

cat > "$D/uv" <<'EOF'
#!/usr/bin/env bash
printf 'uv %s\n' "$*" >> /tmp/rev4476/dry/log/cmds.txt
exit 0
EOF
chmod +x "$D/uv"

cat > "$D/venv/bin/python" <<'EOF'
#!/usr/bin/env bash
# Log the resolved command line; run real python3 for a script file (a missing
# helper then fails as a real venv python fails); no-op the engine smoke
# heredoc (no wheel built, no GPU in the dry path).
printf 'python %s\n' "$*" >> /tmp/rev4476/dry/log/cmds.txt
if [ "${1:-}" = "-" ] || [ -z "${1:-}" ]; then
  echo "DRY: engine smoke import skipped (no wheel built, no GPU)"
  exit 0
fi
exec /usr/bin/python3 "$@"
EOF
chmod +x "$D/venv/bin/python"

printf 'Metadata-Version: 2.1\nName: mlx\nVersion: 0.29.0\n' > "$SP/mlx-0.29.0.dist-info/METADATA"

cat > "$SP/mlx_lm/generate.py" <<'EOF'
import json
import sys


def _model_call(*a, **k):
    return None


def generate(model):
    processed = []
    for input_tokens in range(3):
        # prefill loop
            _model_call(
                input_tokens=processed[None],
                **extra,
            )
    return 0
EOF

: > "$D/log/cmds.txt"
