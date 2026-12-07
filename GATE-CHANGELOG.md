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
| tracer = rocprof-sys 1.3.0 bundle (rocprofv3 absent on the box; v1/v2 broken on this GPU class) | box constraint; worker commits b535733 + cf29fe9, retro-approved by the orchestrator |
| PENDING for the tap: GATE3 binds 10/10 on ALL ten models, scenarios at a 0.5B floor (the "capability model only" exemption dies) | op's "immovable harsh gate" order — confirm or amend in the tap |

Activation: the op's tap commit flips `gate_lock.json` state to `active` and regenerates the gate hashes (this commit's tree is the frozen definition).
