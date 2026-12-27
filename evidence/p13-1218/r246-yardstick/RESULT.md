# R246 yardstick result

Status: COMPLETE on correction attempt 2. Attempt 1: GATE_FAIL at O. Attempt 2 executed R1, O, R2 in 22.083113320870325 seconds.

## Attempt 2 phases

- R1: COMPLETE; median 91.354 ms; spread 0.27200000000000557 ms; n 11; warmups 3; prompt_n 978; elapsed 4.934737760107964 s.
- O: COMPLETE; median 145.08904004469514 ms; spread 10.985244996845722 ms; n 21; warmups 1; prompt_n 978; elapsed 9.607063493924215 s.
- R2: COMPLETE; median 91.365 ms; spread 0.26200000000000045 ms; n 11; warmups 3; prompt_n 978; elapsed 4.931506733875722 s.

## Pre-registered reads

- (a) false; NOT_MET.
- (b) false; NOT_MET.
- (c) false; NOT_MET.
- (d) false; NOT_MET.
- Defect verdict: NOT_ASSIGNED.
- No percentage published.

## Attempt 1

- Status GATE_FAIL; first failed phase O; elapsed 10.192522991914302 s; executed order ["R1", "O"].
- R1: COMPLETE; median 91.324 ms; prompt_n 978.
- O: GATE_FAIL; rc 2; allocation error at rep 13; no R2 phase.
- Correction: the teardown settling guard now requires at least 10 samples and five equal samples; no engine, wheel, model, anchor, or PR change.

## Provenance

- Reference server md5: 3c1f5c632b780f3ec521526ed8a96f6b.
- GGUF md5: 638ab78d9a60d636c768b0f0dbf9dcf7.
- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674.
- Window A driver md5: 827fc065c4d507d7549af16a45b98846.
- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.
