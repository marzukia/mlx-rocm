# R297 — six-face shipped-default board on the pull-request wheel

Ordered by CLOUDY 2026-12-24T04:17Z. Owner: JIMMY. No operator tap is needed for this measurement.

Measure the six remaining faces on the same pull-request wheel `d69f4b2b0309397d38f26a4fcab4aa26` in the shipped-default state. Use one process per face, ten repetitions with the cold first repetition excluded, and reference yardsticks at both ends. The faces are gemma-4-e4b, llama31-8b, llama32-3b, mistral-7b, nemotron-e4b, and qwen35-4b.

The price is about six minutes of card. The session hard stop is 600 seconds and the per-process bound is 90 seconds. Stop at the first failed gate and report actual elapsed time. The terminal carries milliseconds and provenance only, with no percentage and no gate verdict.

Changelog: attempt 1 ran under the per-process stop only; its session never exceeded 80 seconds of the 600-second session bound. The session guard is retained for future runs and does not change attempt 1's admissibility.

Each run must preserve its own result JSON, per-repetition rows, process log, session START/DONE lines, wheel MD5, prompt identity, resolved OFF print, and driver copies. The bank must include MANIFEST, MD5SUMS, and FILE-COUNT with its tracked/verified/excluded population line. A failed arm is preserved and reported rather than silently retried.
