# High-ROI decode work brief — 2026-12-29

Operator priorities: msgId 1587479359114055711 requires the following work: fix the regression without regressing decode; get decode to 80% on all models including MTP; every wake pulse must verify the doer is working on high-ROI levers.

## Question

Which narrow structural changes can fix the phi4-mini prefill regression without regressing decode and bring every model, including all three MTP legs, to at least 80% decode?

## Scope and controls

- Work on the high-ROI decode levers: packed wide QMV selection, dequant scratch/materialisation, and packed versus full-width logits projection.
- Fix the regression without regressing decode. Do not change anchors, gates, answer keys, precision, hardware framing, or the published board without explicit operator permission.
- Use the same harness and frozen pins. Every performance statement must name its leg, regime, units, denominator, device, and reference prefill and decode columns plus the deficit column. Both legs or no verdict.
- Any claim under 2% needs rotated arm order (ABC/BCA/CAB), n>=5 per arm, and a threshold derived from that rotation's own spread. CPU-arm numbers are void.
- No new benchmark, build, model load, merge, deploy, database edit, remote history rewrite, anchor/gate/answer-key change, or vLLM change is authorized by this brief alone; the assigned doer must follow the normal PR and review process.

## Required evidence

- Phi4-mini prefill regression: compare the banked board row against the latest diagnostic terminal, recompute the absolute tok/s and percentage-point delta, and preserve the exactness and full-stream logits limitations.
- Wide versus tiled QMV on identical inputs with path tracing, same harness, same weights, and full-stream plus logits comparisons.
- Cache-hit versus scratch dequant on identical weights with projected bytes and wall time recorded separately.
- Packed versus unpacked logits projection with identical inputs and full-stream/logits hashes; preserve any negative face result.
- MTP k=1, k=2 and k=3 must each reach at least 80% decode against their frozen anchors; no face may be omitted.

## Delivery and exit

- Route through the orchestrator to the doer. One owner per round; no duplicate launch, self-review, or merge.
- Budget: 600000 tokens on input+output+cache_read; reasoning reported separately; no wall timeout requested.
- Push the feature branch to the bare mirror and GitHub, open a PR citing the issue, verify hosted and mirror refs match, and record the PR URL in pr_url before exit. Fresh cross-agent xhigh review follows before any peer merge.
- End after branch push + PR open; no in-run CI wait or inbox loop.
