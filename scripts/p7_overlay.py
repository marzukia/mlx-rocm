#!/usr/bin/env python3
"""P7 overlay (cloudy 12-18, the fix as product code): release the
allocator's cached blocks at the prefill boundary INSIDE the generate
path (the named call: mx.clear_cache() - the wheel's docstring:
"After calling this, get_cache_memory should return 0" - the
ALLOCATOR's cached-block release, nothing to do with compiled
kernels). PLACEMENT IS THE POINT: immediately before the prefill
forward pass (_model_call in the prefill loop), inside the region
the battery times, so the release cost and the re-grow both land in
the measured window (the P3l/S1 arms released OUTSIDE the timer -
that is why the board claim needs this run). GATE:
MLX_ROCM_PREFILL_CACHE_RELEASE, default OFF (the shipped choice); ON =
the legacy paired control (the env gate - the in-session paired control on
the same binary: the flag is the only difference between the arms; the
libmlx is UNTOUCHED - the fix is a python-level call to the existing
binding, so the wheel provenance = the libmlx digest + this file's
md5, stamped per run by the driver).
Idempotent: the marker comment is the guard (a re-run prints
ALREADY-PATCHED + the md5, no double insert). The anchor is the
prefill loop's _model_call (the input_tokens=processed[None] form -
the _step call's input_tokens[None] form is NOT the anchor).
Usage: p7_overlay.py <venv_python> [generate.py path override]
Prints: P7-OVERLAY-START, the venv, the wheel version, the md5
before/after, the anchor check, P7-OVERLAY-DONE."""

import hashlib
import importlib.metadata as m
import os
import sys


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


MARKER = "P7-MLX-ROCM-PREFILL-CACHE-RELEASE"

# the anchor: the prefill loop's forward call (unique - the _step
# call is the input_tokens[None] form, a different line)
ANCHOR = """            _model_call(
                input_tokens=processed[None],"""

OLD_INJECT = """            # P7-MLX-ROCM-PREFILL-CACHE-RELEASE (default ON; OFF =
            # the pre-fix path untouched - the env gate, the
            # in-session paired control on the same binary): the
            # allocator's cached-block release at the prefill
            # boundary (the named call: mx.clear_cache() - after
            # calling this, get_cache_memory should return 0). The
            # release cost and the re-grow both land in the measured
            # window (the battery's timed region).
            if os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE", "1") != "0":
                mx.clear_cache()
"""

INJECT = """            # P7-MLX-ROCM-PREFILL-CACHE-RELEASE (default OFF; ON =
            # the legacy paired control - the env gate, the
            # in-session paired control on the same binary): the
            # allocator's cached-block release at the prefill
            # boundary (the named call: mx.clear_cache() - after
            # calling this, get_cache_memory should return 0). The
            # release cost and the re-grow both land in the measured
            # window (the battery's timed region).
            _p7_release_knob = os.environ.get(
                "MLX_ROCM_PREFILL_CACHE_RELEASE", "0"
            )
            print(
                "P7-PREFILL-CACHE-RELEASE resolved="
                + ("ON" if _p7_release_knob != "0" else "OFF")
                + " knob="
                + _p7_release_knob,
                flush=True,
            )
            if _p7_release_knob != "0":
                mx.clear_cache()
"""


def main():
    if len(sys.argv) < 2:
        print("P7-OVERLAY-ABORT usage: p7_overlay.py <venv_python> [generate.py]")
        sys.exit(2)
    venv_py = sys.argv[1]
    venv_dir = os.path.dirname(os.path.dirname(os.path.abspath(venv_py)))
    gen = (
        sys.argv[2]
        if len(sys.argv) > 2
        else os.path.join(
            venv_dir, "lib", "python3.14", "site-packages", "mlx_lm", "generate.py"
        )
    )
    print("P7-OVERLAY-START {}".format(__import__("time").strftime("%H:%M:%S")))
    print(f"P7-OVERLAY-VENV {venv_dir}")
    print("P7-OVERLAY-WHEEL {}".format(m.version("mlx")))
    if not os.path.exists(gen):
        print(f"P7-OVERLAY-ABORT generate.py not found: {gen}")
        sys.exit(1)
    src = open(gen).read()  # noqa: SIM115
    md5_before = _md5(gen)
    print(f"P7-OVERLAY-GENMD5-BEFORE {md5_before}")
    upgraded = False
    if MARKER in src:
        if INJECT in src:
            print(
                "P7-OVERLAY-ALREADY-PATCHED (the marker is present - no double insert; the md5 stands)"
            )
            print("P7-OVERLAY-DONE")
            return
        if OLD_INJECT not in src:
            print(f"P7-OVERLAY-ABORT unrecognised overlay block: {gen}")
            sys.exit(1)
        src = src.replace(OLD_INJECT, INJECT, 1)
        upgraded = True
        print("P7-OVERLAY-UPGRADE old default ON block replaced")
    else:
        if ANCHOR not in src:
            print(
                f"P7-OVERLAY-ABORT the prefill-loop anchor is not found (the pip version moved? the file is {gen})"
            )
            sys.exit(1)
        if "import os" not in src.split("def ")[0]:
            # the import block (the top of the file): add `import os` after `import json`
            if "import json\nimport sys" in src:
                src = src.replace(
                    "import json\nimport sys", "import json\nimport os\nimport sys", 1
                )
            else:
                print(
                    "P7-OVERLAY-ABORT no import anchor for `import os` (the top block changed)"
                )
                sys.exit(1)
            print("P7-OVERLAY-IMPORT-OS added (the pip generate.py has no `import os`)")
        src = src.replace(ANCHOR, INJECT + ANCHOR, 1)
    open(gen, "w").write(src)  # noqa: SIM115
    md5_after = _md5(gen)
    print(f"P7-OVERLAY-GENMD5-AFTER {md5_after}")
    # the syntax check (a broken generate.py bricks the whole venv)
    import py_compile

    py_compile.compile(gen, doraise=True)
    print("P7-OVERLAY-SYNTAX-OK")
    print("P7-OVERLAY-UPGRADED" if upgraded else "P7-OVERLAY-PATCHED")
    print("P7-OVERLAY-DONE")


if __name__ == "__main__":
    main()
