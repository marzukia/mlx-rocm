# R146 reference partition terminal

STATUS: PARTITION; PARTITION_PUBLISHED=true; BUILD=false; PRODUCT_CHANGE=NONE.
PROVENANCE {"anchor_expected_tok_s": "9609.1", "anchor_form": "generation_attached_cli_n512_threads8", "anchor_tolerance": "0.05", "cli_md5": "ed1c14f381a2fc1a46ed058ded5f1854", "command_txt_md5": "921e65c7eb479f574e3a9434e3d2fe11", "gguf_md5": "638ab78d9a60d636c768b0f0dbf9dcf7", "profiled_a_raw_json_md5": "8c4e418b8e996fca5fbb62c1b03b91fc", "profiled_b_raw_json_md5": "6791ded5025c5e3af2040960bd4ecbc7", "profiled_form": "prompt_only_max_tokens_1", "profiler_md5": "132cb6a860aa84f0457251da97f6aa73", "prompt_id_sha256": "959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da", "prompt_text_sha256": "d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc", "server_md5": "3c1f5c632b780f3ec521526ed8a96f6b"}
FORM prompt_only_max_tokens_1: {"cloudy_vehicle_proven": true, "gate_mis_specified": true, "median_prompt_ms": 90.545, "original_anchor_gate": "FAIL", "prompt_n": 978, "source": "<AGENT_HOME>/work/r116-retile/evidence/p13-1218/r143-anchor-fail/attempt2/anchor.json", "source_md5": "7b6732d527d05ca6e9a7566efa6c74a5", "tok_s": 10801.259042465072}
FORM generation_attached_cli_n512_threads8: {"expected_tok_s": 9609.1, "form": "generation_attached_cli_n512_threads8", "generation_tokens": 512, "lower_tok_s": 9128.645, "prompt_ms": 102.03, "prompt_n": 978, "source": "<AGENT_HOME>/tmp/r146-remote/attempt2/raw/anchor-form/result.json", "source_log": "<HOME>/r146-reference/raw/anchor-form/run.log", "source_md5": "816655a511b80f531615ab8f3907de9e", "status": "PASS", "threads": 8, "tok_s": 9585.416054101735, "tolerance": 0.05, "upper_tok_s": 10089.555}
FROZEN_ANCHOR expected_tok_s=9609.1 repoint=false denominator_changed=false
CLASS arm=profiled-a class=matrix kernel_ms_per_pass=62.095885000000024 launches_per_pass=255 wall_ms_per_pass=92.8684629034251
CLASS arm=profiled-a class=attention kernel_ms_per_pass=9.428890000000003 launches_per_pass=64 wall_ms_per_pass=92.8684629034251
CLASS arm=profiled-a class=other kernel_ms_per_pass=15.015190999999987 launches_per_pass=836 wall_ms_per_pass=92.8684629034251
CLASS arm=profiled-a class=total kernel_ms_per_pass=86.54017800000001 launches_per_pass=1155 wall_ms_per_pass=92.8684629034251
COVERAGE arm=profiled-a ratio=0.9288731136270018 per_rep_min=0.9052391928213702 per_rep_max=0.9338519128960849 band=0.85-1.0 status=PASS
CLASS arm=profiled-b class=matrix kernel_ms_per_pass=62.09368300000002 launches_per_pass=255 wall_ms_per_pass=93.01704494282603
CLASS arm=profiled-b class=attention kernel_ms_per_pass=9.460812 launches_per_pass=64 wall_ms_per_pass=93.01704494282603
CLASS arm=profiled-b class=other kernel_ms_per_pass=15.090078000000013 launches_per_pass=836 wall_ms_per_pass=93.01704494282603
CLASS arm=profiled-b class=total kernel_ms_per_pass=86.65667499999996 launches_per_pass=1155 wall_ms_per_pass=93.01704494282603
COVERAGE arm=profiled-b ratio=0.9288547328307861 per_rep_min=0.9047534388104785 per_rep_max=0.933001141856768 band=0.85-1.0 status=PASS
CONTAMINATION label=CONTAMINATED_FOR_CLASS_PRICING threshold_movement_ratio=0.03
UNTOUCHED kernel=void quantize_q8_1<float>(float const*, void*, long, long, long, long, long, unsigned int, HIP_vector_type<unsigned int, 3u>) class=other grid=8192 1 1 control_ms_per_pass=0.0014 candidate_ms_per_pass=0.00148 duration_ratio=1.0571428571428572 movement_ratio=0.05714285714285716 contaminated=true
UNTOUCHED_KERNEL_ROWS=25 CONTAMINATED_ROWS=1
PRE_REGISTERED_GAPS {"attention": {"absolute_gap_ms": 23.795149000000002, "at_or_above_20ms": true, "candidate_scaled_ms": 33.24, "reference_kernel_ms_per_pass": 9.444851000000002, "signed_gap_ms": 23.795149000000002}, "matrix": {"absolute_gap_ms": 22.355215999999984, "at_or_above_20ms": true, "candidate_scaled_ms": 84.45, "reference_kernel_ms_per_pass": 62.09478400000002, "signed_gap_ms": 22.355215999999984}, "other": {"absolute_gap_ms": 4.397365499999999, "at_or_above_20ms": false, "candidate_scaled_ms": 19.45, "reference_kernel_ms_per_pass": 15.0526345, "signed_gap_ms": 4.397365499999999}}
PRE_REGISTERED_READ larger_absolute_gap_class=attention classes_at_or_above_20ms=['matrix', 'attention'] combination_required=false shortfall_range_ms=24-28 retarget_owner=cloudy
GATEKEEPER_RANKING absolute_gap_ranking=TIED_ABSOLUTE_MS_NOT_RANKABLE rankable_ratio_ranking={"attention":3.52,"matrix":1.36} larger_absolute_gap_class_is_not_resolved_ranking=true
SCOPE build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE.
