# gauntlet report

- GATE-PARITY REF: llama.cpp f10ff3b (reference tree build), device ROCm RX 9070 XT (same card as our arm), -ngl 99, f10ff3b tree build-rocm, temp 0, prompt_sha d28eebdebd05 (banked: harness/pins/llama-anchors-9070xt-1209.json)
- GATE-PARITY-MTP REF: llama.cpp f10ff3b (reference tree build-rocm, libggml-hip, CMAKE_HIP_ARCHITECTURES gfx1201;gfx1036), device ROCm RX 9070 XT (same card as our arm), -ngl 99, f10ff3b tree build-rocm (HIP), temp 0, prompt_sha d28eebdebd05 (banked: harness/pins/llama-mtp-anchors-9070xt-1214.json)
- GATE-LOCK (gate immovability): NOT CHECKED - NOT CHECKED (lock pending_op_tap) - activates on op tap
- GATE1 (validity) phi4-mini id128: PASS [pin: match]
- GATE1 (validity) phi4-mini idfull: PASS [pin: match]
- GATE2 (speed) phi4-mini: PASS [baseline: unbound] - prefill 5596.66 tok/s (978 tok context), decode 72.68 tok/s, 13.759 ms/step
- GATE-PARITY phi4-mini: decode 72.68 vs llama 111.7 (65%; close 39.0 tok/s) | prefill 5596.66 vs llama 9609.1 (58%; close 4012.4 tok/s) [ref gguf Phi-4-mini-instruct.Q8_0.gguf md5 638ab78d]
- GATE3 (answers) phi4-mini: PASS - 10/10 (skipped 5)
- GATE-M (manifest) phi4-mini: SKIPPED (non-evidence run)
- GATE-COMPLETE (row counts): PASS - gate1: 2/2 rows present
- GATE-COMPLETE (row counts): PASS - gate2: 1/1 rows present
- GATE-COMPLETE (row counts): PASS - gate3: 1/1 rows present

## gate3 detail
### phi4-mini
- [ok ] s01 expected `15` got: '15'
- [ok ] s02 expected `3` got: '3'
- [ok ] s03 expected `paris` got: 'The capital of France is Paris.'
- [ok ] s04 expected `pink` got: 'Pink'
- [ok ] s05 expected `bluefin` got: 'The secret code word mentioned in the text above is "BLUEFIN."'
- [ok ] s06 expected `zephyr` got: 'The secret code word mentioned in the text above is "ZEPHYR."'
- [ok ] s07 expected `5` got: '5'
- [ok ] s08 expected `2` got: '2'
- [ok ] s09 expected `ok` got: 'OK'
- [ok ] s10 expected `yes` got: 'Yes.'
- [skip] img01 expected `3` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img02 expected `yellow` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img03 expected `GATE42` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img04 expected `5` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img05 expected `2` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
