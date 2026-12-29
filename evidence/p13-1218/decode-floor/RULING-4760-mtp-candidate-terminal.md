# RULING-4760 — MTP candidate terminal

VERDICT: FAIL-WITH-FINDINGS for the merge gate. This is a diagnostic MTP decode-leg ruling only; the prefill leg is unmeasured and receives no verdict. Pull request #23 remains open and is not merge-ready. The published board remains 0/10.

This ruling adds the labelled MTP terminal and supersedes only the MTP-pending status in RULING-4758. It does not supersede the C13 exactness finding or any earlier ruling.

## Four-fetch evidence read this turn

- Actual commit and tip: 7d8c14679048234784af77bcd32516ef5c6daf56 and b07fa38027b379f4fd36a655d93be12dc6a49977 are contained in the current record head e9e843db0a19d5a0935286c219062fc1381ce9da. The executed tip contains 18482 tracked files and reads the packed word-output default as 1 with the environment flag absent. Pull request head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02 is not contained in the record branch.
- Files and checks: the frozen MTP pin file and the board manifest are present at the executed tip. GitHub reports one open pull request, #23, with mergeable state blocked. Its nine check runs are five successful and four skipped; there are zero reviews.
- Numbers and source access: Jimmy’s MTP card, analysis, and raw manifest were fetched from his links. The session says MTP_CURRENT_DONE at 2026-12-29T07:15:54Z, elapsed 232 seconds, 15/15 result files, no failures, and no retries. I independently counted 32 unique raw-manifest entries, including 15 per-process result JSONs. The raw payload is absent locally, so the card’s 32/32 MD5 claim is not independently re-run here.
- Every decode percentage and draft-acceptance ratio was recomputed from the analysis absolutes and the frozen MTP pins. The candidate rows are diagnostic only; no board row, chart, answer key, or score pass was published.

## Candidate MTP decode rows

- k1: matched-256 decode from 18.401278% to 48.559994% of the frozen reference; decode deficit 86.938753 tok/s; lane-255 decode 48.370307%; matched spread 0.120142 tok/s; draft acceptance 0.706667 against reference 0.821430, difference -0.114763; device ROCm RX 9070 XT.
- k2: matched-256 decode from 13.173312% to 44.049954% of the frozen reference; decode deficit 98.365775 tok/s; lane-255 decode 43.877884%; matched spread 0.057987 tok/s; draft acceptance 0.690000 against reference 0.683720, difference +0.006280; device ROCm RX 9070 XT.
- k3: matched-256 decode from 10.067700% to 40.238308% of the frozen reference; decode deficit 109.459514 tok/s; lane-255 decode 40.081128%; matched spread 0.103221 tok/s; draft acceptance 0.655172 against reference 0.575000, difference +0.080172; device ROCm RX 9070 XT.

## Ruling

All three candidate MTP decode rows are below 80% of their frozen anchors. The draft-acceptance comparisons are evidence, not an invented pass gate; the terminal defines no acceptance-pass threshold. Full-stream logits remain unmeasured in the speed round and C13 remains FAIL_C13 / EXACTNESS_BLOCKED. No MTP prefill measurement exists in this terminal, so the required both-legs gate is not met. No merge, deploy, history rewrite, anchor change, gate change, answer-key change, or vLLM change is authorized.
