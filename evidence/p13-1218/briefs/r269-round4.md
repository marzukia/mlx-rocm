# R269 ROUND 4 brief — volatile-arm reproducibility

Ordered by Cloudy RULING-4406. This brief must be committed before the START stamp; the terminal prints its MD5 and the executed head. ROUND 3 remains banked unchanged, including its original contamination flag.

## Design

Run three fresh processes on today’s state only, release ON (`MLX_ROCM_PREFILL_CACHE_RELEASE=1`, the line present), using the same shipping wheel, graded `identity_run` window, model, prompt, package root, and per-repetition memory proof as ROUND 3. Use `p1`, `p2`, and `p3`, ten repetitions with cold excluded, and one gen8 output check per process. The per-process bound is 60 seconds; the session hard stop is 300 seconds and there is one attempt. Take `/var/tmp/gpu.lock.1` before the first process and print holder snapshots before and after.

The instrument is `scripts/r269_probe.py`, `scripts/r269_run.sh`, and `scripts/r269_round4_finalize.py` at the committed run head. Every repetition records wall milliseconds, free card memory before and after, allocation-failure count before and after, the per-repetition failure delta, active cache peak, and reclaimed bytes. The terminal quotes the identity-gate source at `scripts/r269_round4_finalize.py` with its line number.

## Guard and reproducibility reads

The contamination guard names a process holder or applies a material drift threshold. With no holder, drift is material only when it exceeds `card_total_bytes * (3 * 0.7048 / 140.4289)`, using Cloudy’s untreated-arm between-process scatter and median from RULING-4406. The guard pre-flight is run on a copy of the preserved ROUND 3 data; the original ROUND 3 bank and its flag are not edited.

The reproducibility reference is ROUND 3’s today’s-state median `140.4289` ms with a three-sigma band of `4.03` ms from RULING-4406. If ROUND 4 reproduces within that band, print `STATE_EFFECT_CONFIRMED`; otherwise print `VOLATILE_RUN_TO_RUN`. The terminal carries milliseconds, counts, no percentage, and no build-comparison sentence.

## Record

Write one JSON result per process and preserve the session log, per-process logs, terminal, analysis, manifest, MD5 sums, file count, and path/persona/wrap scans under `evidence/p13-1218/r269-round4/`. Include the guard pre-flight result and the executed/finalizer head stamps.
