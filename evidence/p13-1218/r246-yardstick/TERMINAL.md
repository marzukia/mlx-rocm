# R246 terminal

Session=COMPLETE attempt=2 start=2026-12-23T09:22:02Z done=2026-12-23T09:22:24Z elapsed_s=22.083113320870325
Attempt1=GATE_FAIL first_failed_phase=O elapsed_s=10.192522991914302
CAUSE=UNNAMED

## Phase terminal

- R1: COMPLETE; median 91.354 ms; spread 0.27200000000000557 ms; n 11; warmups 3; prompt_n 978; elapsed 4.934737760107964 s.
- O: COMPLETE; median 145.08904004469514 ms; spread 10.985244996845722 ms; n 21; warmups 1; prompt_n 978; elapsed 9.607063493924215 s.
- R2: COMPLETE; median 91.365 ms; spread 0.26200000000000045 ms; n 11; warmups 3; prompt_n 978; elapsed 4.931506733875722 s.

## Reads

- (a) condition_met=false outcome=NOT_MET
- (b) condition_met=false outcome=NOT_MET
- (c) condition_met=false outcome=NOT_MET
- (d) condition_met=false outcome=NOT_MET
- defect_verdict=NOT_ASSIGNED

## Correction record

- Attempt 1 teardown used two samples; the O phase stopped on an allocation error at rep 13.
- Attempt 2 used the one allowed correction round with a longer settling guard and completed all phases.

## Provenance

- reference_server_md5=3c1f5c632b780f3ec521526ed8a96f6b
- gguf_md5=638ab78d9a60d636c768b0f0dbf9dcf7
- control_wheel_md5=637ff91e27b1ed966bec41335bd6e674
- window_a_driver_md5=827fc065c4d507d7549af16a45b98846
- decode=FROZEN anchors=UNCHANGED vllm=UNTOUCHED pr=UNCHANGED
