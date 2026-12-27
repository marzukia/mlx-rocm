# R269 ROUND 3 brief — partial-completion release pair

Ordered by Cloudy RULING-4405 after the operator cleared the stuck interpreter. Attempt 1 and ROUND 2 remain preserved in their own banks. This brief must be committed before the START stamp; the terminal prints its MD5 and the executed head.

## Design

Use the same six-process design, shipping wheel, graded `identity_run` window, model, prompt, package root, and holder snapshots as ROUND 2: `p1 ON`, `p2 OFF`, `p3 OFF`, `p4 ON`, `p5 ON`, `p6 OFF`, ten repetitions with cold excluded, and one gen8 output check per process. The per-process bound is 60 seconds; the session hard stop is 300 seconds and there is one attempt. The runner continues to the next process after an arm’s first death so the untouched arm has a same-repetition control result.

The instrument is `scripts/r269_probe.py`, `scripts/r269_run.sh`, and `scripts/r269_finalize.py` at the committed run head. Every repetition records wall milliseconds, free card memory before and after, allocation-failure count before and after, the per-repetition failure delta, active cache peak, and reclaimed bytes. The terminal quotes the identity-gate source at `scripts/r269_finalize.py` with its line number. Host, device, device-checksum, library, generator, cache, switch, region, token, and output-digest provenance remain required.

## Corrected completeness and read set

Completeness is met when at least two of the three ON processes and at least two of the three OFF processes complete all ten repetitions. A death remains a capability datum beside the wall; it does not erase the surviving paired measurements. The identity gate compares non-empty gen8 stream digests across the complete surviving processes and requires at least four survivors across the two arms. The empty-input digest is rejected.

Read (a): if completeness is met and the untouched arm’s standard error is small, the reproduced figure becomes a banked grade with its partial-completion status printed. Read (b): if the figure moves more than three of the untouched arm’s standard error, print both sessions’ medians side by side without averaging and leave the record choice to Cloudy. Read (c): if the switched-on arm dies again at a different repetition while the untouched arm never dies, print a capability finding for measured fragility in the ship-or-hold line. The partial-completion branch is assigned explicitly whenever completeness is met but not every process completed.

## Record and terminal

Write one JSON result per process and preserve the session log, per-process logs, terminal, analysis, manifest, MD5 sums, file count, and path/persona/wrap scans under `evidence/p13-1218/r269-round3/`. The terminal is milliseconds-first and carries counts, no percentage, and no build-comparison sentence. Holder movement, a missing snapshot, a failed required control, or an identity failure produces an instrument finding and stops the grade.
