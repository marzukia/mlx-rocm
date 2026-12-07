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
