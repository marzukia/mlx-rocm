# Supplied-rate corrections

STATUS: SUPPLIED_RATE_NOT_MEASURED. The supplied rate is 1790000000000 B/s; the measured R40z-b rate is 556863422598.1176 B/s.

- `evidence/p13-1218/r39-phase-read/bounds.json`: P convert bytes=292552704; supplied-rate bound=0.1634372648044693 ms; measured-rate bound=0.52535808984375 ms.
- `evidence/p13-1218/r19-split-key-read/r19_price.json`: with_partial_writes_B_per_pass bytes=1755697152; supplied-rate=0.9808363977653631 ms; measured-rate=3.152832599075318 ms.
- `evidence/p13-1218/r19-split-key-read/r19_price.json`: combine_read_final_write_B_per_pass bytes=975366144; supplied-rate=0.544897287150838 ms; measured-rate=1.751535662818909 ms.
- `evidence/p13-1218/r19-split-key-read/r19_price.json`: extra_scratch_B_per_pass bytes=195035136; supplied-rate=0.10895817653631286 ms; measured-rate=0.35023872656250005 ms.
- `evidence/p13-1218/r32-shared-tile-price/analysis.json`: minimal_SV_subset layers=31 bytes=4446801100.8; supplied-rate=2.484246425027933 ms; measured-rate=7.985442965625 ms.
- `evidence/p13-1218/r32-shared-tile-price/analysis.json`: minimal_SV_subset layers=32 bytes=4590246297.6; supplied-rate=2.564383406480447 ms; measured-rate=8.243037900000001 ms.
- `evidence/p13-1218/r32-shared-tile-price/analysis.json`: full_SV_upper_bound layers=31 bytes=10375869235.2; supplied-rate=5.796574991731844 ms; measured-rate=18.632700253125 ms.
- `evidence/p13-1218/r32-shared-tile-price/analysis.json`: full_SV_upper_bound layers=32 bytes=10710574694.4; supplied-rate=5.9835612817877095 ms; measured-rate=19.233755100000003 ms.
- `evidence/p13-1218/r32-shared-tile-price/analysis.json`: SVK_upper_bound layers=31 bytes=11858136268.8; supplied-rate=6.624657133407821 ms; measured-rate=21.294514575 ms.
- `evidence/p13-1218/r32-shared-tile-price/analysis.json`: SVK_upper_bound layers=32 bytes=12240656793.6; supplied-rate=6.838355750614525 ms; measured-rate=21.9814344 ms.
- `evidence/p13-1218/r40y-acc-residency/attempt2-admission-fail/occupancy/board.log`: traffic_bytes_per_prompt=6442450944; supplied-rate added_ms_best_case=3.599; measured-rate=11.569176000000002 ms.
- `evidence/p13-1218/r40y-acc-residency/attempt2-admission-fail/occupancy/candidate.log`: traffic_bytes_per_prompt=6442450944; supplied-rate added_ms_best_case=3.599; measured-rate=11.569176000000002 ms.
- `evidence/p13-1218/r40z-resource-read/copy.json`: attention_full_width_BF16 bytes=5216403456; supplied-rate=2.914191874860335 ms; measured-rate=9.367473682617188 ms.
- `evidence/p13-1218/r40z-resource-read/copy.json`: attention_packed_q8_alternative bytes=4411097088; supplied-rate=2.464300049162011 ms; measured-rate=7.921326682617188 ms.
- Historical supplied-rate context remains in `GATE-CHANGELOG.md`, `evidence/p13-1218/r12b-r14-ruling/ruling.md`, `evidence/p13-1218/r15-memory-read/read.md`, `evidence/p13-1218/r15_probe.py`, `evidence/p13-1218/r18-ruling/ruling.md`, `evidence/p13-1218/r19-ruling/ruling.md`, `evidence/p13-1218/r27-inner-loop-read/`, `evidence/p13-1218/xface_probe.py`, `evidence/p13-1218/xface_run.sh`, and `evidence/p13-1218/xfacea1/`; the structured bounds above carry the corrected figures and no historical value is presented as a new measurement.
