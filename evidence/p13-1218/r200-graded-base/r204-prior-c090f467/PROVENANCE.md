# R204 provenance

SOURCE_HEAD=a0ca09a9f4d41d98d02c93fafe4453e0fe95e652; PRODUCT_DIFF=qmm.hip only, 154 insertions relative to ff7bb258; RULING=4306.
PROBE_1=start_iso=2026-12-22T21:45:34Z; done_iso=2026-12-22T21:47:34Z; elapsed_s=120; rc=124; cause=fresh /var/tmp/r204-probe-build timed out while compiling unrelated objects; no compiler error and no full build.
PROBE_2=start_iso=2026-12-22T21:47:44Z; done_iso=2026-12-22T21:48:17Z; elapsed_s=33; rc=0; build_temp=/var/tmp/r203-full-build; existing-tree compile-only probe.
BUILD=start_iso=2026-12-22T21:48:36Z; done_iso=2026-12-22T21:51:35Z; elapsed_s=179; build_rc=0; wheel_md5=86e9002d6f57039887b902f9283c2310; build_temp=/var/tmp/r204-full-build; scratch=/var/tmp/r204-full-tmp.
SCREEN=start_iso=2026-12-22T21:51:35Z; done_iso=2026-12-22T21:51:45Z; elapsed_s=9.914; rc=0; runs=2/2; route_proof=PASS; probe_count=218 each; fire_count=32; chunk_offsets=0/2048/4096/6144 elements; a_stride=1; a_shape=[978,2048].
PAIRED_EXACTNESS=words_match=true; generated_tokens=[976,88835,540,52186,382,261,9800,3675]; stream=adc48af7fc0a03dc; control_logits=fa9481807e1b8f01502dd875cc315c7dffeb4a11b4226c46d9aacb1017494089; candidate_logits=84bc930b2a791cde61fe1688d75e89c99d61d7817b9d174094d203dd191846ea; reconciliation=false.
ACCURACY_GATE=FAIL; winner_unchanged=false; above_8_steps=200060/200064; changed_elements=200064; mean_bfloat16_steps=275.846615090831; worst_bfloat16_steps=946.040386626286; top64_inside=0; card_runs=0/8; card_allowed=false.
RAW_SOURCES=raw/results and raw/logs copied from the Neon screen; provenance/ contains build, probe, round, and script records. Text files were sanitized for fleet identifiers before commit.
STOP=ACCURACY_GATE_FAIL_AWAITING_CLOUDY; Decode=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; VLLM=UNTOUCHED. No speed sentence; Cloudy computes percentages.
