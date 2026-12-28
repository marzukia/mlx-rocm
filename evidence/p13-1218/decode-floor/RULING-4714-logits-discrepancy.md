# RULING-4714 — logits discrepancy and current decode-uplift terminal

VERDICT: BROKEN for RULING-4516’s claim that the hybrid does not change the logits digests; FAIL-WITH-FINDINGS / HOLD for pull request #23 at head 6f7510fadf42fd6c2185566c7f0c732fc07bf274. C13 remains FAIL_C13 / EXACTNESS_BLOCKED. No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is ordered.

## Scope and supersedure

RULING-4516 is not edited; this is a named correction to its generalized logits statement. RULING-4713 remains the ruling for f0c806afb8a4c53d440a11841b0badb9c94580af. This ruling is the current terminal ruling for 6f7510fadf42fd6c2185566c7f0c732fc07bf274 and does not rewrite either earlier file.

## Source reads this turn

- RULING-4516 at record head fa112af85805c1d146769c17b5d286c306653608 says “The hybrid does not change the logits digests” and “C13 unchanged: FAIL_C13 / EXACTNESS_BLOCKED”.
- The two-face raw bank inspected at /tmp/decode-uplift-inspect/hybrid-final contains 8 JSON result files, 8 logs, and session.log. The named /var/tmp/decode-uplift-f0c8/hybrid-final path is absent on this host. Every JSON says valid=true and complete=true, repo_head=6f7510fadf42fd6c2185566c7f0c732fc07bf274, wheel_md5=23c5d178d906c00925044208dc6e97d0, and harness_md5=80cda9160219d6d3a02b53aad8b9b230. The harness file md5 at the pull-request tip independently reads 80cda9160219d6d3a02b53aad8b9b230; the wheel digest is self-reported, not a fresh-build proof.
- The seven-face analysis inspected at /tmp/decode-uplift-inspect/analysis-final.json and REPORT-final.md names final head 6f7510fadf42fd6c2185566c7f0c732fc07bf274 and current head 39a50e7d70a6e6586a6f3645ed914e8bd9369250. Its scope flags say anchor_changed=false, answer_key_changed=false, board_row_changed=false, exactness_gate_changed=false, merge_claimed=false, deploy_claimed=false, and vllm_changed=false.
- The pull-request diff from f0c806afb8a4c53d440a11841b0badb9c94580af to 6f7510fadf42fd6c2185566c7f0c732fc07bf274 changes only harness/f32_logits.py, with 27 insertions and 9 deletions. At 6f7510fadf42fd6c2185566c7f0c732fc07bf274, five check runs succeeded and four were skipped; commit status is pending with zero statuses; formal reviews equal 0; merge state is BLOCKED and review decision is REVIEW_REQUIRED.

## Recomputed findings

1. Logits differ: the raw output_gate logits_sha256 values are phi4-mini hybrid 84b883eeb91365d5908537f3fb0bf49005ecb425af8da4e51089ecb0154f7a60 versus full-off db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4, and gemma-4-e4b hybrid ccf51c2f12ab6b6d5736c9892328a50d33f19c5ed73531f309e4f432db14b818 versus full-off 60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe. The raw R454_G6B_OUTPUT and R454_G6B_ARM_DONE log lines independently carry the same full hashes. The probe defines the hash as SHA-256 of the float32 array bytes; the tensors are not stored, so the hash was not recomputed from tensor bytes.
2. Eight-token streams match, but whole streams do not always match: using the probe’s own stream_sha definition, the output eight-token hashes recompute to adc48af7fc0a03dc for phi4-mini and 983936ba9bae06ec for gemma-4-e4b in both arms. Phi4-mini’s full 512-token arrays are equal and their full-stream hash is 58e53916347f3df2 in both arms. Gemma-4-e4b’s full arrays are not equal: hybrid has 239 distinct IDs and hash 0c83261ffb2cc63e, while full-off has 242 distinct IDs and hash 5f937d2cbbf616a7. In the seven-face analysis, first-eight-token arrays match for all seven faces, but full generated arrays differ for gemma-4-e4b, llama31-8b, llama32-3b, and nemotron-e4b; all seven faces have different logits hashes. Thus the analysis field tokens_match=true is an eight-token gate result, not whole-output equality.
3. The quoted two-face rates are point readings, not graded rows: phi4-mini hybrid rep0 recomputes to 91.445572947 tok/s = 81.867120% of the frozen 111.7 tok/s anchor, and gemma-4-e4b hybrid rep0 recomputes to 59.143652008 tok/s = 54.864241% of the frozen 107.8 tok/s anchor, using 511*1000/median_decode_ms. Rep1 gives 91.466294256 tok/s = 81.885671% and 59.105040720 tok/s = 54.828424%, respectively. Each face/arm has 2 result files and steady n=1 in each file, below the standing median-of-at-least-5-processes rule.
4. The seven-face analysis is also ineligible as a graded row: it has 3 process entries per arm. Recomputed means and medians match the stored tok_s_mean and tok_s_median values, but REPORT-final.md publishes means and the standing rule requires at least 5 processes. Using the frozen anchors, the final mean ruler gives 2 of 7 autoregressive faces at or above 80%: llama31-8b 83.539006% and mistral-7b 84.294234%. The three-entry median consistency check also gives 2 of 7. Phi4-mini is 79.901095% by the mean and 79.892037% by the three-entry median, below 80%. No MTP rows are present, and the banked board remains 0 of 10 rows at or above the trigger.
5. Provenance is not banked: the two-face inspect directory has 0 MD5SUMS files and 0 RAW-FILE-LIST.json files. The seven-face raw result bank is not present in the inspected directory; only analysis-final.json and the reports are present. The included r454_g6b.sh names old head 069c73830fd4f0934d30cd62e6b04948c85556e4 and old wheel ef04c7be047fa4be0ae8148d7ec4338d, not the final head or wheel. battery-final-session.log contains start lines but no DONE line. These artifacts are diagnostic evidence, not a banked graded terminal.

## Required next work

Jimmy must bank the final-wheel raw bank on the pull-request branch with the actual driver and launcher snapshots, per-run result files, MD5SUMS, raw file list, and terminal. Graded evidence must use at least 5 processes per arm and publish the median and spread. Jimmy must also bank fresh whole-output and logits proof at 6f7510fadf42fd6c2185566c7f0c732fc07bf274 or its successor and obtain a fresh peer review. Cloudy’s self-dispatch cope check remains held until mirror prepare is healthy, as piboy ordered; the peer route is requested for the actual pull request.

## Checks

- Format: git diff --check passed.
- Persona leak: new diff hits 0; tree family hits 25 pre-existing; content scrub remains a branch item.
- Line wrap: the repository detector passed the ruling and failed a deliberate bad case as expected.
- Worktree cleanliness: clean after push; the verdict surface is this tracked ruling and the peer-review request.
