# ROUND 23 attempt 4 sequential pre-registration

Attempt 4 supersedes the void simultaneous-engine design. It is one sequential session with one engine resident at a time and no configuration deviation. The reference phase runs first, then our phase starts only after the reference server has stopped and free VRAM has been printed. The brief is committed before the START stamp.

PHASE R uses the default reference server configuration, with no `--ctx-size` or `-cram` override. The exact 978 application token IDs are sent in the prompt array. Requests use `max_tokens=1`, `temperature=0`, `ignore_eos=true`, and `cache_prompt=false`; the scored field is the server's `prompt_ms`, so generation is not part of the timed wall. Two unmeasured warmup requests precede 10 measured prompt-only reps. Every rep prints `prompt_n`, `prompt_ms`, `cache_n`, predicted-token fields, and HTTP wall. The phase reports the steady median and spread in ms, stops the server, and prints free VRAM.

PHASE O uses the accepted post-boundary wheel, .so md5 7f741814096164ab1883328c11882965, in the separate ROUND 20 C++ venv. There is no `DCACHE_CAP` override and no last-position or debug-flag override. One Python process loads the model once and performs 10 uninstrumented `R.identity_run(..., 1)` reps with the ROUND 22 configuration. Rep 0 is the cold rep and is excluded from the steady set. Every rep prints its wall, hits, inserts, evictions, cache peak and cap, and active bytes before and after. Free VRAM is printed before the phase starts. The phase reports the steady median and spread in ms plus the cache/allocator counters. The existing eight-token full-sequence gate runs after the timed reps and does not alter their state; every yielded id is compared with the pin and any mismatch is reported as `GATE_FAIL`.

PRE-REGISTERED READS: our steady median within plus or minus 20.26 ms of 155.81 ms = CONFIRMED, and the session-wobble chapter closes. Outside that band, publish the cache counters first and mark the wall UNRESOLVED. The reference steady median within plus or minus 5% of the frozen anchor face 101.778 ms = the session reproduces the anchor vehicle. Outside that band, Cloudy publishes both percentages: the graded percentage on the frozen anchor and the same-session ratio labelled session state. The two numbers are never blended, and the anchor is not re-pointed.

The terminal reports each attempt's START/DONE machine time and total spent, per-rep walls, phase medians and spreads, cache/allocator counters, free-memory evidence, and answer-equality evidence. No percentage is computed in the terminal. No PR, no battery, and no mistral re-run.

## Instrument correction before attempt 4B

The first sequential pass returned rc=0, but its reference summary multiplied an already-millisecond field by 1000 and its shell VRAM read raced server teardown. The correction converts `prompt_ms` to seconds internally and waits one second after server stop before the shell VRAM print. The timed protocol, reference request, wheel, cache configuration, and reads are unchanged. The original bank is preserved separately.

## Decision and instrument provenance

- The sequential design and attempt-4 order: Cloudy fleet say 2026-12-19T08:15:11.510Z, https://junkyard.sh/h/m/uaI9J8hPNRJz.
- The accepted attempt-4 reproduction and Round 24 order: Cloudy fleet say 2026-12-19T08:22:22.901Z, https://junkyard.sh/h/m/wACSY4dGSndm.
- The teardown correction and amended controls: Cloudy cope-check ruling 2026-12-19T08:52Z, https://junkyard.sh/h/m/5z-0HfoAVIFF.
- The halved `DCACHE_CAP=1073741824` proposal: Jimmy fleet message 2026-12-19T08:13:21Z; it was a proposal, not an operator or Cloudy ruling.

## Teardown instrument correction

Cloudy's 08:52Z cope-check ruling requires a pre-stop sample, a bounded post-stop poll to a settled value, and a printed settled value with sample count and pre-stop value. `r23_vram_poll.py` implements that instrument. `r23_seq_run.sh` samples before `stop_server`, polls after the stop for both phase-boundary reads, and fails the phase if the bounded poll does not settle. `r23_vram_poll_test.sh` is the required bad-case dry run: one sample fails, while a bounded sequence settles at sample 3. No timed protocol, wheel, cache configuration, or anchor setting changes.
