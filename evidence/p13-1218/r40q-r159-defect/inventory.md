# R40q R159-path defect read

STATUS: NO_CARD_FILE_ONLY; COPE_4238_BROKEN; R40O_AND_R40P_VOID; NO_BUILD_GPU_RUN_PR_MERGE; VLLM=UNTOUCHED; ANCHOR=UNCHANGED.

## Source and defect site

COPE-4238 isolated the defect to the R159 kernel path. The preserved R159 source is `evidence/p13-1218/r40g-product-delta/raw/r159-flash.hip`, whose MD5 `48860fa486e270d233d4ef09a010910b` matches `ba7c28dfcd769a49b804f5d7c5306606d000cd55`. The preserved PR source is `evidence/p13-1218/r40g-product-delta/raw/pr-flash.hip`, whose MD5 `3c1e2a3874f41461ecde371febb03e75` matches PR tip `ff7bb2589018cc079e375d65d5d44e89dc19fffc`. R40i records restored head `573233c96e954578636116f867351707b407f989` taking the R159 flash file from `ba7c28d` and QMM from `ff7bb258`; the comparison therefore uses the banked source pair, not an unavailable commit object.

Defect site: `mlx/backend/rocm/flash_attention_wmma.hip`. In the R159 source, the template default is `BLOCK_DW=128` at line 113 and the device `DW` uses it at line 130. The host sets `dw_max=64` for R159 at line 697, computes the host allocation at lines 705-707, and launches `kernel_sdpa_flash_wmma<DT,C,DD,BM,BN>` at lines 796-798 without overriding `BLOCK_DW`. The host request is 16,384 B while the 128-wide device template implies the 32,768 B Q/K/V region. The PR source instead has consistent 128-wide host and device paths at lines 128, 643, and 684.

NUMERICAL_CHANGE: `WIDTH_CONTRACT_MISMATCH` between the 64-wide host request and the 128-wide device template. This is not a dtype-width change and not a missing barrier at the named rescale site. The R159 register-rescale multiply is at lines 414-424; the PR LDS store/scale/reload path is at lines 405-429. Both sources contain the rescale fence and workgroup synchronization at R159 lines 401-402 and PR lines 373-374. R161 independently named the same host/device DW contract mismatch and explicitly claimed no source-level reorder; this read does not claim re-association either.

## Falsifiable prediction and measured bound

Prediction: on PR tip `ff7bb258`, taking the R159 source at `573233c96e954578636116f867351707b407f989`, instantiate a real 64-wide two-chunk D=128 path with `BLOCK_DW=64`, use `Q_CHUNKS=N_DCHUNKS` and `Q_sh+dc*BLOCK_M*Q_PAD`, and match the host smem allocation while leaving the S accumulation sequence and register rescale intact. The repaired route must preserve the pinned token ids and logits, pass the output-quality gate in the same log, and retain at least 12 ms of the measured 14.528370 ms route saving. Any output collapse or gain below 12 ms falsifies the lever.

Measured bound: `14.528370 ms`, from the R40i restored-flag `138.530489 ms` versus shipping `153.058859 ms`, churn-free steady nine at the graded 978-token shape. This is route-level measured context, not a guaranteed repair gain. The R40r pre-registered threshold is 12 ms plus the output gate. No unmeasured phase share or typed candidate constant is used as a price.

## Closed-member history, addressed by name

- R94, K-block scratch handoff: the R129 audit names the missing `__threadfence()` after `pend(7)` at the global S/V reuse boundary and records that `d4428f7` removed the fence pair. Later rows cross that boundary; deterministic repeats do not clear the missing fence. This is a fence-history member, not the R159 DW defect. Evidence: `evidence/p13-1218/r129-kblock-handoff/step1-verdict.md`.
- R106, matrix swing: the R109 read records control `68.327991 ms/pass` versus candidate `79.929999 ms/pass` at identical 125 launches, a `+11.602008 ms/pass` move with an empty QMM product diff. It is an instrument warning, not proof of a matrix mechanism; R108 separately records the `27.606363 ms/pass` required bar without a card. Evidence: `evidence/p13-1218/r109-matrix-path/page.md` and `evidence/p13-1218/r108-register-budget/page.md`.
- R111, register-resident family: the R37 STEP B terminal records R111 contact `+1.34 ms` with moved scores and R111-port `-10.38 ms` with moved scores. The family is closed at three data points; no round 4 or PR. Evidence: `evidence/p13-1218/r37-step-b/terminal.md`.
- R37, register-resident port: round 2 produced rc=139 from a null scratch pointer and the repair at `9ef2512`; STEP B then closed `CLOSED_NOT_DELIVERABLE_WALL_NEGATIVE_AND_NOT_BIT_EXACT`, with all four arms CHURNED and candidate logits moved. Evidence: `evidence/p13-1218/r37-round2-fault/step-a.md` and `evidence/p13-1218/r37-step-b/terminal.md`.

These histories constrain the repair; they do not replace the current DW-contract proof.

## R40r handoff after Cloudy's R40q ruling

No card is run in this read. After Cloudy passes R40q, rebuild the R159 route on PR tip `ff7bb258` taking source `573233c96e954578636116f867351707b407f989`, with one paired two-by-two at the graded 978-token shape and steady nine. Each arm must print its environment with the EMPTY assertion, generated token ids, top-1 value, top-1 minus top-10 margin in the same log, pins, churn counters, and wheel stamp. Keep one result file per run plus a manifest. Budget one build plus one paired session, roughly 2 to 4 minutes of card, with a hard stop at 300 seconds and actual elapsed reported. A repaired route holding at least 12 ms of the measured 14.528370 ms and passing the output gate makes the stack a live candidate; gain under 12 ms or continued output collapse makes the lever evidenced-dead.
