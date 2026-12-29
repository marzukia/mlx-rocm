#!/usr/bin/env python3
"""P13.2b round 6 (a) (the cloudy 19:09Z ruling: the capture lever is parked;
the campaign moves to the operation-tax lever; round 6 (a) = measure the
build cost = the unbounded term): per token, the wall of building the step
(the model call returning the logits array, the lazy graph construction)
versus the wall of completing it (the mx.eval, the GPU completion), reported
separately, phi4, ~30 steps, plus the per-step node/op count for the same
run (the export_to_dot [label count, the primitive-op class). That prices
the CPU dispatch share directly, with no capture in the loop.

The B-lines mark the sub-steps. The per-step op count is measured in the
same run (the DOT export between the build and the eval, not timed into
either wall). The med + the mean are reported per class (the build wall,
the eval wall). The op count is expected constant per step (the same
graph shape every decode step).
"""

import hashlib
import os
import re
import sys
import time
from datetime import UTC, datetime

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R
from mlx_lm.generate import make_prompt_cache

model_src = sys.argv[1]
prompt_path = sys.argv[2]
N_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30
DOTFILE = "/tmp/r6a_graph_%d.dot" % os.getpid()  # noqa: UP031


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


B("0-START", "steps=%d" % N_STEPS)  # noqa: UP031

model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
B("2-LOAD-DONE", "prompt_toks=%d" % len(ids))  # noqa: UP031

cache = make_prompt_cache(model, max_kv_size=None)
logits = model(mx.array([ids]), cache=cache)
mx.eval(logits)
first_token = int(mx.argmax(logits[0, -1]))
B("3-PREFILL-DONE", "first_token=%d" % first_token)  # noqa: UP031

build_walls = []
eval_walls = []
op_counts = []
stream = []
for i in range(N_STEPS):
    cur = stream[-1] if stream else first_token
    # The build wall (the model call returning the logits array, the lazy
    # graph construction, the CPU side).
    t0 = time.perf_counter()
    logits = model(mx.array([[cur]]), cache=cache)
    t1 = time.perf_counter()
    # The per-step node/op count (the DOT [label count, the primitive-op
    # class, measured in the same run, not timed into either wall).
    mx.export_to_dot(DOTFILE, logits)
    with open(DOTFILE) as f:
        content = f.read()
    op_counts.append(len(re.findall(r"\[label", content)))
    # The eval wall (the mx.eval, the GPU completion).
    t2 = time.perf_counter()
    mx.eval(logits)
    t3 = time.perf_counter()
    build_walls.append(t1 - t0)
    eval_walls.append(t3 - t2)
    tok = int(mx.argmax(logits[0, -1]))
    stream.append(tok)

bmed = sorted(build_walls)[len(build_walls) // 2]
emed = sorted(eval_walls)[len(eval_walls) // 2]
bmean = sum(build_walls) / len(build_walls)
emean = sum(eval_walls) / len(eval_walls)
B(
    "10-BUILD-WALL",
    "med=%.4f ms/step mean=%.4f n=%d" % (bmed * 1000, bmean * 1000, len(build_walls)),  # noqa: UP031
)
B(
    "11-EVAL-WALL",
    "med=%.4f ms/step mean=%.4f n=%d" % (emed * 1000, emean * 1000, len(eval_walls)),  # noqa: UP031
)
B(
    "12-OP-COUNT",
    "min=%d max=%d const=%s"  # noqa: UP031
    % (min(op_counts), max(op_counts), "yes" if len(set(op_counts)) == 1 else "no"),
)
B("13-STREAM-SHA", hashlib.sha256(",".join(map(str, stream)).encode()).hexdigest()[:16])
B("14-STREAM-HEAD", " ".join(map(str, stream[:16])))
B("15-DONE", "")
