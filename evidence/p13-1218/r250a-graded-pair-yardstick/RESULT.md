# R250A graded-pair yardstick result

Status: GATE_FAIL. The single attempt stopped at P1 before any measured repetition; session rc=1, error FIRST_FAILED_PHASE:P1, elapsed 5.487744461977854 s. No P2, P3 or P4 ran and no retry was made.

## P1 phase evidence

- Phase: P1; start 2026-12-23T11:25:34Z; done 2026-12-23T11:25:37Z; status GATE_FAIL; error RuntimeError: REFERENCE_SERVER_NOT_READY.
- Reference server md5: 3c1f5c632b780f3ec521526ed8a96f6b; GGUF md5: 638ab78d9a60d636c768b0f0dbf9dcf7; prompt_n gate: 978.
- Measured walls: []; median: NOT_RUN; spread: NOT_RUN.
- Server error lines: ["LLVM ERROR: IO failure on output stream: Disk quota exceeded"].
- Lock: /var/tmp/gpu.lock.1; pre-arm occupants and settled free-memory samples are preserved in attempt1/session.log.

## Session reads

- No graded wall was produced. P2 control, P3 candidate and P4 yardstick were not run.
- The R250 C1 wall remains in its own evaluator-defect bank and is never averaged with this attempt.

## Provenance

- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674.
- Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d.
- Window A driver md5: 827fc065c4d507d7549af16a45b98846.
- Original runner md5: a000331642195c939c6a850417ff4fb9.
- Reference server md5: 3c1f5c632b780f3ec521526ed8a96f6b.
- GGUF md5: 638ab78d9a60d636c768b0f0dbf9dcf7.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.
