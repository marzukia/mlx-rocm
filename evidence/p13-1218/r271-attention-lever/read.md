# R271 attention-lever price — zero card

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; PENDING_CLOUDY_REVIEW.

## Artifact read

- `evidence/p13-1218/r168-pr-partition/terminal.md:7` prints `CLASS arm=pr class=attention kernel_ms_per_pass=34.871985999999964 launches_per_pass=97 wall_ms_per_pass=152.1125810686499`.
- Attention share is `34.871985999999964 / 152.1125810686499 * 100 = 22.925116223136005` percent of that measured pass. This is a partition share, not a saving.
- `evidence/p13-1218/r22-fragment-read/read.md:13` prints `A same-work reference-rate ceiling gives 28.500003799999995-9.428890000000003 = 19.0711138 ms of saving`; line 15 names `19.0711138 ms` as the only surviving fragment/structure ceiling.
- `evidence/p13-1218/r40o-measured-funding-basis/analysis.json:113,174` independently prints `best_measured_ceiling_ms=19.071` and `saving_ms=19.071`.
- `evidence/p13-1218/r40l-reference-excess/inventory.md:7` says the typed candidate constants `33.24` and `19.45` are retired as funding inputs. The ceiling used here is therefore the exact banked `19.0711138 ms`; the approximate `19.4 ms` wording is not treated as a new measurement.
- `evidence/p13-1218/r269-round3/RULING-4406.md:16,21` banks the current grade as `76.76 per cent — FAIL, 5.374 ms short` and names the parked attention lever as the remaining candidate.

## Discriminating prediction

The reference point is the fixed state on the shipping build with the line removed: `132.5972 ms` in the graded `identity_run` window, wheel `2c9dfd4e5611b5defd39e3d745d4c95d`, prompt length `978`.

A real lever must move that wall to `132.5972 - 19.0711138 = 113.5260862 ms` if the full banked ceiling is realised. The minimum gate-clearing target is `132.5972 - 5.374 = 127.2232 ms`. A result below `127.2232 ms` is a win; a result inside the fixed-state reproduction band around `132.5972 ms` is a null.

The following must not move: the eight-token output digest `adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15`, the prompt length, the shipping wheel, or the non-attention classes beyond their own paired noise. No narrower dtype, no wider dtype, and no materialised full-width weight copy is allowed.

## Proposed structure and resource budget

The proposed structure is `BM=128` with two serialized 64-row M chunks, preserving the 64-wide head-dim slice and the existing WMMA fragment form. `evidence/p13-1218/r16-parallel-decomposition/read.md:24-26` names that structure and keeps total FLOPs unchanged. It is a layout/scheduling change, not a precision trade: bf16 inputs and f32 accumulation remain unchanged, the head-dim slice remains unchanged, and no full-width weight copy is materialised.

LDS arithmetic: Q `8192 B` plus K/P `8192 B` gives `16384 B` per workgroup. The labelled LDS capacity is `65536 B` per CU, so `floor(65536 / 16384) = 4` blocks per CU. The proposed grid is `24*ceil(978/128) = 192` workgroups instead of `384`; derived grid LDS is `192*16384 = 3145728 B` instead of `384*16384 = 6291456 B`. The per-workgroup request stays `16384 B`.

Register arithmetic: the banked compiler excerpt at `evidence/p13-1218/r157-resource-occupancy/compiler-resources.json:20-24` gives `vgpr_count=164` and `max_flat_workgroup_size=256`. The proposed shape uses `128` threads, below that limit. Baseline demand is `128*164 = 20992` registers per workgroup. The conservative proposed budget cap is `178` VGPR per thread, giving `128*178 = 22784` registers per workgroup. The labelled register-capacity model is `65536` registers per CU, so the cap is `22784 / 65536 * 100 = 34.765625` percent of that model. The R9 control comparison is `128*177 = 22656`, a `128`-register increase. This is a labelled budget model, not a measured hardware limit or a new absolute VGPR gate.

Derived global scratch, if the existing per-workgroup form is retained: baseline `384*4096*4 = 6291456 B`; proposed `192*4096*4 = 3145728 B`.

## Cost and next gate

Cost is file reads only: zero card, zero build, zero GPU run. Cloudy review is required before R272. The R272 paired graded-window run must preserve the output digest and print the wall, wheel, prompt, window, and non-attention class evidence.
