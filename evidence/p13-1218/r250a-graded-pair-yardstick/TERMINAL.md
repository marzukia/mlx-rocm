# R250A terminal

Session=GATE_FAIL attempt=1 start=2026-12-23T11:25:31Z done=2026-12-23T11:25:37Z elapsed_s=5.487744461977854 lock=/var/tmp/gpu.lock.1
Error=FIRST_FAILED_PHASE:P1
CAUSE=UNNAMED
Publication=MILLISECONDS_ONLY

## P1 terminal

- P1 status=GATE_FAIL start=2026-12-23T11:25:34Z done=2026-12-23T11:25:37Z error=RuntimeError: REFERENCE_SERVER_NOT_READY reference_server_md5=3c1f5c632b780f3ec521526ed8a96f6b gguf_md5=638ab78d9a60d636c768b0f0dbf9dcf7 prompt_n=978 median_ms=NOT_RUN spread_ms=NOT_RUN walls=[].
- server_error_lines=["LLVM ERROR: IO failure on output stream: Disk quota exceeded"]
- P2, P3 and P4: NOT_RUN. No retry inside this round.

## Opening and lock witness

- Lock path: /var/tmp/gpu.lock.1; append succeeded.
- Pre-arm occupants and ten settled free-memory samples are in attempt1/session.log.
- The dry run resolved all four commands and printed both wheel md5s, the reference server md5 and the GGUF md5.

## Provenance

- control_wheel_md5=637ff91e27b1ed966bec41335bd6e674
- candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d
- window_a_driver_md5=827fc065c4d507d7549af16a45b98846
- original_runner_md5=a000331642195c939c6a850417ff4fb9
- reference_server_md5=3c1f5c632b780f3ec521526ed8a96f6b
- gguf_md5=638ab78d9a60d636c768b0f0dbf9dcf7
- decode=FROZEN anchors=UNCHANGED vllm=UNTOUCHED pr=UNCHANGED
