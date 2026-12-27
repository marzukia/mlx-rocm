# R40l no-GPU invocation comparison

STATUS=R40L_NO_GPU_STOP_TIMED_REGIONS_DIFFER
BUILD=NOT_RUN DECODE=FROZEN GPU_ARMS_RUN=0
SOURCE_HEAD=0cbec298809bf7b83394a88c99fb605111480433 WHEEL_SO_MD5=a892e1b192434cd4e81e19e71dbdb027
PATH_SCRUB=<HOME> replaces the actual home directory in tracked text; the raw session remains on the host.

## Resolved original commands

- A (`s1-flag-off-timer`, original timeout 196 s): `env -u MLX_ROCM_RETILE_ATTENTION PYTHONPATH=<HOME>/r116-attempt5/venv/lib/python3.14/site-packages:<HOME>/r116-attempt5/deps R89_PYROOT=<HOME>/r116-attempt5/venv/lib/python3.14/site-packages R70_REPO=<HOME>/r116-retile R70_EXPECTED_SO_MD5=a892e1b192434cd4e81e19e71dbdb027 R70_BINARY_SOURCE=R116_s1-flag-off-timer R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R115_TIMER_ARM=1 timeout 196 <HOME>/r116-attempt5/venv/bin/python <HOME>/r116-attempt5/r115_probe.py phi4-mini <HOME>/models/Phi-4-mini-instruct-q8full <HOME>/r116-attempt5/raw/s1-flag-off-timer unprofiled`
- B (`s1-control-unprofiled`, original timeout 240 s): `env -u MLX_ROCM_RETILE_ATTENTION PYTHONPATH=<HOME>/r116-attempt5/venv/lib/python3.14/site-packages:<HOME>/r116-attempt5/deps R89_PYROOT=<HOME>/r116-attempt5/venv/lib/python3.14/site-packages R70_REPO=<HOME>/r116-retile R70_EXPECTED_SO_MD5=a892e1b192434cd4e81e19e71dbdb027 R70_BINARY_SOURCE=R116_s1-control-unprofiled R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R115_TIMER_ARM=0 timeout 240 <HOME>/r116-attempt5/venv/bin/python <HOME>/r87-attempt1/r70_probe.py phi4-mini <HOME>/models/Phi-4-mini-instruct-q8full <HOME>/r116-attempt5/raw/s1-control-unprofiled unprofiled`
- Command construction: `evidence/p13-1218/r116-retile/scripts/r116-run.sh:38-52,93`; original timeout evidence: `evidence/p13-1218/r116-retile/session.log:10,30`.

## Field-by-field diff

- Same: flag-off environment, Python path, wheel MD5, source repo, model, prompt, face, 10 reps, output gate, residency requirement, QMM trace setting, and unprofiled mode.
- Different environment metadata: A has `R70_BINARY_SOURCE=R116_s1-flag-off-timer` and `R115_TIMER_ARM=1`; B has `R70_BINARY_SOURCE=R116_s1-control-unprofiled` and `R115_TIMER_ARM=0`.
- Different driver script: A uses `<HOME>/r116-attempt5/r115_probe.py` (MD5 `827fc065c4d507d7549af16a45b98846`); B uses `<HOME>/r87-attempt1/r70_probe.py` (MD5 `5d146fba2cac726ffa50c913740d6821`).
- Different output directory: A uses `raw/s1-flag-off-timer`; B uses `raw/s1-control-unprofiled`.
- Different remaining timeout: A=196 s; B=240 s. This is the session cap remaining, not the per-rep timed region.
- A timed region: `r115_probe.py:424-437` starts the wall before `timed_identity_run(..., 1)`; `timed_identity_run` is defined at `r115_probe.py:265-311`.
- B timed region: `r70_probe.py:330-344` starts the wall before `R.identity_run(..., 1)`; `harness/run.py:252-257` at source head `0cbec298` delegates to `generate_step(..., max_tokens=1)`.
- A evaluation inside the wall: explicit prefill cache evaluation at `r115_probe.py:292`, asynchronous first-decode evaluation at `:304`, and final `mx.eval(y)` at `:308`.
- B evaluation inside the wall: `generate_step` evaluates prompt-cache states at installed `mlx_lm/generate.py:461`, asynchronously evaluates the first decode at `:477`, and evaluates the first token at `:485`; its loop also enqueues the next step at `:481-483` before the first-token eval.
- 8-token generation inside the wall: NO for both. A runs the output gate after the rep loop at `r115_probe.py:560-567`; B runs it after the rep loop at `r70_probe.py:458-465`. Neither 8-token output gate is part of a per-rep wall.

## Read

TIMED_REGIONS_DIFFER=YES. The two invocations are different jobs, so the original A/B wall pair is not comparable. Per Cloudy's R40l stop rule, `READ(c)=FIRED`, no GPU arms were started, and the 130.74044603854418 ms reading is struck from the board as a face reading. No A/B delta, rotation, or percentage is claimed.

Existing source evidence: both original result files have `valid=true`, `evictions=0` in all 10 reps, prompt SHA `959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da`, wheel MD5 `a892e1b192434cd4e81e19e71dbdb027`, and identical graded output pins `db90f032...`, `3cb65cad...`, and `adc48af7...`.
