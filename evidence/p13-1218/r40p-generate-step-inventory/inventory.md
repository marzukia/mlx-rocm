# R40P generate-step source inventory

STATUS: R40P-GENERATE-STEP-INVENTORY; NO_CARD_FILE_ONLY; NO_GPU; NO_BUILD; NO_PERCENTAGE_CLAIM; DECODE=FROZEN; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.

## Provenance and region definitions

The installed package read is `mlx-lm` version `0.32.2`. The exact installed `mlx_lm/generate.py` has MD5 `b6d0fc6763a7cabedff830e8ea7ab1e7`; the preserved probe has MD5 `827fc065c4d507d7549af16a45b98846`; the preserved harness has MD5 `aa8c62bc9d01b2f6cb4fa75436e33b17`; the preserved board driver has MD5 `5d146fba2cac726ffa50c913740d6821`. The remote read printed `Name: mlx-lm` and `Version: 0.32.2`. No package code was executed for this source read.

Window A is `r115_probe.py:265-311`, `timed_identity_run`. Window B is `r70_probe.py:330-344` calling `harness/run.py:252-257`, which drains `generate_step(..., max_tokens=1)` in a list comprehension. The exact banked board driver has its pre-rep clear at `r70_probe.py:246` and its line-324 clear on the dry-run return path; the timed wall starts at line 330. The inventory uses the actual preserved lines.

Counts are for one 978-token phi4-mini prompt with `prefill_step_size=2048`, `kv_bits=None`, no logits processors, window B `max_tokens=1`, and the default cache-release environment. The prompt loop makes one 977-token prefill chunk and one one-token tail. Counts below are explicit calls in the two source paths, not operations hidden inside model or cache implementations.

## Inventory table

| Step | Source file:line | Inside A? | Inside B? | Count A / B per prompt | Expected cost basis |
|---|---|---|---|---|---|
| Prompt-cache creation | `generate.py:379-383`; `r115_probe.py:281` | YES | YES | 1 / 1 | Shared setup; UNPRICED; no residual assignment. |
| Prefill-chunk model call | `generate.py:452-458`; `r115_probe.py:290` | YES | YES | 1 / 1 | Shared 977-token chunk; UNPRICED. |
| Final prompt-tail model call | `generate.py:476` through `_step` at `generate.py:396-402`; `r115_probe.py:299` | YES | YES | 1 / 1 | Shared one-token tail; UNPRICED. |
| Extra decode `_step(y)` | `generate.py:482-483` | NO | YES | 0 / 1 | B-only second decode model call; N2 token-term context is 6.5615 ms, not an independent price for the whole row. |
| Cache-state evaluation | `generate.py:461`; `r115_probe.py:292` | YES | YES | 1 / 1 | Shared cache-state sync; UNPRICED. |
| First-token async evaluation | `generate.py:477`; `r115_probe.py:304` | YES | YES | 1 / 1 | Shared enqueue; UNPRICED. |
| Extra-decode async evaluation | `generate.py:483` | NO | YES | 0 / 1 | B-only enqueue; part of the N2 token-term context, with no separate price. |
| First-token synchronization | `generate.py:485`; `r115_probe.py:308` | YES | YES | 1 / 1 | Shared token sync; UNPRICED. |
| Logprob normalization, sampler, and squeeze | `generate.py:415,428-430`; `r115_probe.py:300-303` | YES | YES | 1 / 2 | B executes the sequence for the tail and the extra decode; the extra copy belongs to the token-term context and is otherwise UNPRICED. |
| Cache quantization hook | `generate.py:426,460`; `r115_probe.py:291` | YES | YES | 1 / 3 | Host call overhead is UNPRICED; `kv_bits=None` makes actual quantization work zero on every call. |
| Pre-chunk allocator clear | `generate.py:450-451`; `r115_probe.py:288-289` | YES, conditional | YES, default | 1 / 1 | O1/O2/O3 are instrument configurations; the combined O1-minus-O3 arithmetic is 13.3229 ms, not a product-state claim. |
| Post-chunk allocator clear | `generate.py:474`; `r115_probe.py:295` | YES | YES | 1 / 1 | O2-minus-O3 arithmetic is 7.1316 ms; O2 and O3 remain instrument configurations. |
| Post-yield allocator clear | `generate.py:490-491` | NO | YES | 0 / 1 | B-only generator-teardown clear; UNPRICED and eligible for a future paired card. |
| Progress callback bookkeeping | `generate.py:437,467,486` | NO | YES | 0 / 3 | Default callback is a lambda, but the Python calls execute; host overhead is UNPRICED. |
| Logits-processor canonicalisation and token concatenation | `generate.py:417-423,462-465` | NO | CONDITIONAL, ZERO | 0 / 0 | No processors are supplied on this path; no cost is assigned. |
| Generator drain and list-comprehension teardown | `harness-run.py:257`; `generate.py:489-493` | NO | YES | 0 / 1 | B resumes the generator after the first yield; host machinery is UNPRICED. |
| Stream context entries | `generate.py:407,432`; `r115_probe.py:278` | YES | YES | 1 / 3 | B has the outer context and two `_step` contexts; host machinery is UNPRICED. |

The B-only rows are the extra decode step and its async/logprob/sampler work, the post-yield clear, progress callbacks, generator drain and teardown, and the additional `_step` stream and quantization-hook calls. Shared rows are retained so the table does not double count the common prefill work. No row is assigned a measured share of the 23.7668 ms residual without a new paired measurement.

The extra decode is asynchronous. This source read does not assert that its GPU work synchronizes before the B wall ends; the N2 control remains the only measured token-term context.

## Falsifiable prediction

Suppressing only the post-chunk `mx.clear_cache()` in window A moves its median by 7.1316 ms. The prediction uses the R40O-CLEARS O2-minus-O3 arithmetic delta and does not treat O2 or O3 as product states. If the paired median shift is not within 3 ms, the prediction is falsified; any churn or pin move makes the arm VOID. The fall-through branch is therefore explicit, and no card is spent by this read.
