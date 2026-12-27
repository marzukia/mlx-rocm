# Void output defect ruling

- Ruling pointer: Cloudy R40i ruling 2026-12-21T16:14:32Z.
- Class error: a wall was banked as performance without an output-quality gate.
- Gate law: A run wall may not be quoted as a performance figure unless its own log carries generated token ids for the pinned rungs and a logit-sharpness line with top-1 value and top-1 minus top-10 margin; a collapsed margin or repeating token cycle is a DEFECT.
- Affected bank: evidence/p13-1218/r159-run; figures: 133.65329313091934 ms and logits 6fe69fcf; status: VOID_OUTPUT_DEFECT.
- Affected bank: evidence/p13-1218/r40f-default-route-cross-build; figures: 138.32497491966933 ms and 133.6533 ms reference; status: VOID_OUTPUT_DEFECT.
- Affected bank: evidence/p13-1218/r40h-pristine-board; figure: 138.32497491966933 ms trace-on reference; status: VOID_OUTPUT_DEFECT.
- Affected bank: evidence/p13-1218/r40i-c9-restore; figures: 138.53048905730247 ms, 138.9855279121548 ms, and the 138.32497491966933 ms reference; status: VOID_OUTPUT_DEFECT.
- Qwen35 discrepancy: QWEN35_ROUND_DISCREPANCY: round1 median_ms=272.39989396184683 spread_ms=28.052957030013204; round2 median_ms=263.95567599684 spread_ms=2.957188757136464; discrepancy_fraction=0.03199104521286339; AVERAGING=SUPPRESSED_PENDING_OUTLIER_SCREEN.
