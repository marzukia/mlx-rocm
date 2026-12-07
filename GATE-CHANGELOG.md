# Gate change log

Every change to the gate — battery text, scenarios, thresholds, gauntlet list, gate code — is recorded here with the order that caused it. A gate change without a log entry and a re-lock is a moved goal post and is a gate violation.

## v1 (2026-12-07, state: pending op tap)

| change | cause |
|---|---|
| identity generation 512 → 1024 tokens | op order: "Change the gate to ensure degeneracy at longer outputs like 968 are captured too" |
| low-diversity collapse detector (<20% unique over the window) | same op order — periodic degeneracy (the 107:1 class) must be caught without an 8-in-a-row run |
| GATE-M manifest gate (kernel inventory + driver block; unparsable = FAIL, NO MERGE) | op order: "Not a status note a FAIL - NO MERGE" |
| identity prompt framed per model chat flag | first-run evidence: instruct models degenerate on raw long-form prose (gate1 failure mode, T1) |
| s07 scenario rewritten (story → pure arithmetic) | first-run evidence: six models gave six different wrong answers (4, 1, 7, 7, 5, 7) = defective item |
| scenario budget 128 → 512 + special-token strip | first-run evidence: qwen3 thinking phase ate the budget; detokenizer left a special token in the exact-match text |
| **GATE1 length ladder: identity test runs at 128 tokens AND full length (~970), each with its own stream pin, both bind** | op order: "What about the 128 and 1024 token tests to make sure no degeneration" - length-dependent degeneracy (T1: 128 clean / 965 degenerate) is now standing gate coverage, not a one-off diagnostic |
| **Gauntlet floor raised to >=3B (op order: "Can our model gauntlet be 3b or bigger")**: dropped qwen25-0.5b, llama32-1b, qwen3-1.7b, gemma2-2b - six models remain (llama32-3b, phi4-mini, qwen3-4b, mistral-7b, llama31-8b, gemma2-9b). Sub-3B parity probes cancelled except qwen3-4b (in-gauntlet) |
| **Serial test execution (op order: "Just do the tests serially")**: all GPU test runs queue one-at-a-time on the box - parity probes, fix re-tests, full gauntlet; no concurrent GPU load |
| s10 reworded: false-world-knowledge premise -> "In this story, all cats like fish. Whiskers is a cat. Does Whiskers like fish?" (run-2 evidence: 4 models argued with the premise) |
| scenario budget 512 -> 1024, uniform for all models (qwen3-4b s09: thinking still eats 512) |
| **v1 FLOOR (op 12-07, "Option A" + "make sure all the models can pass it with temp=0 first")** | s01 17x23 -> 7+8 (15); s02 148/4 -> 12/4 (3); s07 -> 9-4 (5); s04 one-word constraint — two-digit arithmetic and open-ended phrasing are above the 0.5B floor; s03/s05-s10 unchanged. GATE3 binds 10/10 on ALL ten models. VALIDATION RULE: all ten models must pass the floored set at temp=0 (greedy) BEFORE the gate activates; a post-fix miss is settled by the parity arm (model weakness -> question floored further, logged; backend defect -> fix) |
| tracer = rocprof-sys 1.3.0 bundle (rocprofv3 absent on the box; v1/v2 broken on this GPU class) | box constraint; worker commits b535733 + cf29fe9, retro-approved by the orchestrator |
| GATE3 binding: 10/10 on ALL ten models (op chose Option A, 12-07) | supersedes the "capability model only" proposal; exemption dead |

Activation: the op's tap commit flips `gate_lock.json` state to `active` and regenerates the gate hashes (this commit's tree is the frozen definition).

## v1.1 (2026-12-07, state: pending op tap)

| change | cause |
|---|---|
| **s09 correct reasoning parser (op 12-07, cloudy relay): per-model `thinking` in gauntlet.json (none x5, free x1 = qwen3-4b); exact-kind scenarios grade the ANSWER SEGMENT, contains-kind keep full-text matching. PRE-REGISTERED RULE (fixed before the first graded run; model-agnostic, expected-value-free): free-text thinking = answer is the FIRST non-empty line of the output (verified on 1024-token s01+s09 outputs: qwen3-4b emits the answer before trailing verification reasoning); tag-based = strip through the last close tag. Same function in run.py gate3 + llama_arm.py (the parity arm grades identically - the both-arms-fail s09 verdict was under raw-stream grading and is re-adjudicated under this parser)** | op ruling: NOT reword, NOT thinking-off - the gate grades the answer part of a thinking model's output; pre-registration is the gate (a rule fitted to the observed answer after the fact is F1-class); byte-identity gate: the 5 non-thinking models + all contains-kind rows grade unchanged |

## v1.1.1 (2026-12-07, state: pending op tap)

| change | cause |
|---|---|
| **s09 parser rule refinement (free-text form)**: strip a leading span-tagged thinking block before taking the first non-empty line as the answer. Re-registered BEFORE the next graded run (v1.1 rule failed s09 in rerun7 pass1 21:09Z: the chat template makes qwen3-4b open the span before the answer - first non-empty line = the whole think block, not the answer). Rule stays expected-value-free; tag-based branch unchanged; byte-identical in both arms | rerun7 pass1 evidence (s09 graded FAIL under v1.1, output opens with the span under the chat template); pre-registration discipline preserved - the refined rule is banked here before any graded run uses it. ONE pre-registration break, documented per cloudy ruling 12-07: v1.1 was pre-registered before its first graded run and failed at that run - the chat template beat the rule (span opens before the answer), not a fitted-after; this v1.1.1 is the re-registration |

## Guard wave (op order 12-07: "dispatch adversarial review ... tell me if it's missing any additional integrity guards")

| change | cause |
|---|---|
| Lock v2: canonical target set (adds arm, build.sh, changelog, DESIGN.md), tap binding (lock must equal the tap commit's copy), pins covered + hashed, no no-op "PASS" pre-activation ("NOT CHECKED") | review F1/F2/F8 (run 3939) |
| pin/baseline setting = operator act (OP_APPROVAL env required, exit 2) + speed-baseline writer with schema (decode+prefill tok/s, commit, clock, op ref) | review F1 |
| GATE2: baseline validated, ±5% band BOTH ways incl. prefill, unbound post-activation = FAIL, clock state sampled into result + manifest + baseline | review F3 |
| row-count assertions (expected verdicts per model×gate; short count = FAIL "incomplete run"), empty model list = hard stop, judged-empty = no pass | review F6 |
| bound-state markers on every gate line ([pin: ...] / [baseline: ...] / GATE-M SKIPPED) | review F7 |
| pr_evidence: fail-closed (no PR = exit 2), machine line (commit + report-md5 + manifests-md5 + dirty), venv python explicit, run-uuid out dir | review F5/F13 |
| parity arm: under the lock, params from gauntlet.json, gguf md5 + llama-cli version recorded, temp files out of the tree | review F8 |
| battery schema validation on load (kind, expected, unique ids); early-stop notes (diverse short = noted, not failed); model HF revision in manifest; dead prefill_tokens key removed | review F14/F15/F16/F9 |

Findings (full): https://drop.junkyard.sh/a42016cf73669b7c43831981.html
