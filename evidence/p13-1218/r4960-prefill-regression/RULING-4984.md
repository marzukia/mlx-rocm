# RULING-4984 — rollback and decode continuation

VERDICT: ROLLBACK ORDERED. PR #23 remains blocked. Decode work resumes from the known-good rollback; the prefill regression is not fixed forward.

Operator orders banked verbatim:
- msgId 1588855586970148938: `I’d it’s not fixed roll back to when the regression occured there’s no point trying to fix this`
- msgId 1588855630582644748: `And continue tackling decode from the rollback this is stupid`

Authority and target:
- RULING-4983 at 8e26c7ba5e30ab896f71c56ceb60053173a38e06 holds the displayed prefill regression and voids the chart as a same-harness verdict.
- Known-good rollback target: a68409628a769bb6d9ee3f14f82cfd6a63b69f55, the verified PR #22 merge.

Required Jimmy execution:
- Create a fresh rollback branch at a68409628a769bb6d9ee3f14f82cfd6a63b69f55. Preserve evidence and git authorship; do not rewrite history or merge main.
- From that rollback, resume the existing MTP structural decode lever using evidence/p13-1218/r4960-next-lever/MTP-NEXT-LEVER-BRIEF.md at f69a178ab576fb182204335f8c9d41c6a6156655.
- Run five distinct processes per leg and arm with rotated order, raw reference and arm payloads, code and library fingerprints, prompt and token gates, stream hashes, and draft acceptance.
- Require byte exactness, targeted pytest with independent OS status, one result file per run, and a terminal card pushed to hosted GitHub and the bare mirror with matching readbacks.
- Expected gain: restore the known-good prefill baseline and improve decode. No numerical gain is claimed before measurement.
- No merge or deploy until decode, prefill, exactness, and required CI gates pass. No anchor, gate, answer-key, or vLLM change is authorized by this order.
