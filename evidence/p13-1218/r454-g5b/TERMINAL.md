# R454 G5b terminal card

- **G5B-3 STOPPED: THE PACKED ACTIVITY PROOF PASSED, BUT THE PHI4 LOGITS DIGEST MOVED. G5B-4 TIMING WAS NOT RUN. THE ANSWER-KEY MOVE IS LEFT TO THE OPERATOR.**
- G5b-0 mechanism read is banked in `G5B-0-MECHANISM.md`; no card preceded it.
- G5b-1 record-tip pre-flight and build passed in 179 s at head `069c7383`; harness `80cda916…`, qmm `092dd6e0…`, wheel `ef04c7be…`, 12 float-wide symbols, import gate passed.
- G5b-2 activity proof passed in 5 s with one result file and 13 wrapper debug lines containing `packed_word_output=1`.
- G5b-3 Phi4 returned one result file in 5 s and stopped before the other faces. Stream and eight tokens matched; logits moved from expected `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4` to actual `84b883eeb91365d5908537f3fb0bf49005ecb425af8da4e51089ecb0154f7a60`.
- No answer key was re-pinned and no timing session was bought after the moved digest.
