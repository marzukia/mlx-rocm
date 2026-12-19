VERDICT: BROKEN

Provenance correction 2026-12-19: producing fleet job 4113; card branch cope/1219z.

# cope-1219z — read-only judgement audit, gatekeeper rulings, P13.2b LPX (lpxa1 / lpxprinta1)

Six claims re-derive clean from the artifacts (A1, A2 at hash level, A3, A8 at pointer level, A9, and the direction of A4). Four load-bearing assertions are contradicted by the source I read: the FLOPs figure under A5 (10x low, and the ratio it feeds runs the wrong way), the exhaustiveness and the 3 ms threshold under A10, the causal pairing under A7, and the two-session corroboration plus the 0.4% ruler under A6. A4's stated reason does not support A4's stated handling, and A4 (void that session's whole timing column) contradicts A6 (which keeps that session's decode pair).

## Provenance (my own reads, before any claim)

- The named tip does not hold. `git rev-parse origin/gdn-fused` = `8ee236e`; `e10c7f6` is its parent. The tip moved after the framing was written, and the move is itself about one of the claims below (A8): `8ee236e` publishes the signed KVSET row. Everything in this card is read at `e10c7f6` (the audited state) and re-checked at `8ee236e` where the two differ.
- Worktree HEAD at arrival was `84ad05a` (an ancestor of `e10c7f6`, the 12-18 card commit); it does not contain the lpx/r11-r15 banks. I read the audited state out of the object store and out of a throwaway worktree, and filed this card on `cope/1219z` from `e10c7f6`.
- Speed numbers in this card carry their source line and their denominator. Ratios are named against the arm they divide.

## A1 — the option is live (flag read at call time, shape differs)

Source: `evidence/p13-1218/lpxprinta1/lpxprint_phi4-mini_REF.log:7` (`flag_env=<absent>`), `:12-13` (`B-LPXDBG-CALL flag=0 hidden_shape=(1, 978, 3072)` / `B-LPXDBG-RETURN flag=0 out_shape=(1, 978, 200064)`), `:148` (the shape print); `lpxprint_phi4-mini_FIX.log:7` (`flag_env=1`), `:12-13` (`flag=1` in, `(1, 1, 200064)` out), `:149`. The same file in both arms: `REF:4` and `FIX:4` carry flag-file md5 `7d57c584…`, `:5` site-packages modules = 0, `:6` flag-string count = 2.

My arithmetic: `(1,978,200064)` = 195,662,592 elements vs `(1,1,200064)` = 200,064 → 978x rows removed. llama31 pair on the same prints (`lpxprint_llama31-8b_REF.log:14-15`, `:246` = `(1, 1022, 128256)`; `…_FIX.log:14-15`, `:246` = `(1, 1, 128256)`).

Stronger than the claim, and this is the part the claim misses: the option is live on the **timed** path, not only on the shape probe (`lpxprint.py:98` is the probe; the timed legs feed the chunked prompt forward at `(1, P-1, K)`). phi4 REF returns `(1, 977, 200064)` for that call (`lpxprint_phi4-mini_REF.log:150-151`), phi4 FIX returns `(1, 1, 200064)` (`lpxprint_phi4-mini_FIX.log:1758-1759`). Call-shape histogram I counted per arm (both faces): 1 x `(1,P)`, 15 x `(1,P-1)`, 48 x `(1,1)` in REF and the same 15/48 counts in FIX.

Finding: HELD, independently verified, and the wiring proof holds on the arm that carries the wall.

## A2 — output content unchanged by the option

Source, per arm and per leg (all six hash cells that exist):

| face / leg | lpxprinta1 | lpxa1 | equal |
|---|---|---|---|
| phi4 prefill | `lpxprint_phi4-mini_FIX.log:693` `3cb65cad26f0a517` x3 | REF `lpx_phi4-mini.log:514`, FIX `:2393` same | yes |
| phi4 decode | `lpxprint_phi4-mini_FIX.log:2157` `f615b071b8926fe8` | REF `lpx_phi4-mini.log:1891`, FIX `:3770` same | yes |
| llama31 prefill | REF `…_REF.log:1166`, FIX `…_FIX.log:1166` `6ae9e4d22c4670b9` x3 | REF `lpx_llama31-8b.log:890`, FIX `:4179` same | yes |
| llama31 decode | REF `…_REF.log:3664`, FIX `…_FIX.log:3664` `cdf16f3eb80dcb59` | REF `lpx_llama31-8b.log:3301`, FIX `:6590` same | yes |
| phi4 REF (both legs) | no hash printed (rc=1, see A3) | — | n/a |

`lpxa1/session.log` prints the pair gate itself as `match=True` on both legs for both faces (`lpx_phi4-mini.log:3771`, `lpx_llama31-8b.log:6591`). 6 of 6 arm-leg cells match, 0 mismatch, 1 cell has no data.

What the hash actually is: `sha_stream` hashes the printed token ids (`lpxprint.py:54-55`; `lpx_battery.py:45`). The prefill leg hashes `identity_run(…, 1)` = **one token** (`lpxprint.py:118`, `harness/run.py:252-257`); the decode leg hashes `[int(t2)]` = **one token** (`lpxprint.py:133-134, 145`; `lpx_battery.py:67, 76`). So each cell is a hash of a single decimal id: ~9 bits of discrimination, and it proves only that the argmax at the surviving position is the same. The claim as written ("output content is unchanged by the option") is broader than any artifact: the option deletes 977 of 978 output rows, and nowhere in the tree is the surviving row's logits content hashed — the bit-identity of that row is asserted in prose (`harness/f32_logits.py:28-31`) and never measured.

Finding: HELD on hash equality (recomputed from the raws). The generalization is over-stated: the content gate is one token per arm per leg, and phi4 face has no REF-side content datum in this session at all.

## A3 — the reference arm died on an allocation, printed no timing

Source: `lpxprinta1/session.log:5` `LPXPRINT-ARM phi4-mini REF rc=1`. `lpxprint_phi4-mini_REF.log:191-193` (`HSA exception: MemoryRegion::BlockAllocator::alloc failed.` x3), `:194-204` the traceback: `lpxprint.py:114` → `harness/run.py:257` → `mlx_lm/generate.py:461` (`mx.eval([c.state for c in prompt_cache])`) → `RuntimeError: [malloc_async] Unable to allocate 50331648 bytes (HBM full after cache reclaim)`, `:205-206` the allocator stats. No `B-LPXPRINT-PREFILL` and no `B-LPXPRINT-DECODE` line exists in that file (it ends at `:206`).

Two corrections to the framing:
- The failed request is 50,331,648 B = 48 MiB = 4096 x 3072 x 4 (a cache-shaped array), not the logits array. The 783 MB logits allocation had already **succeeded** at `:148` before the death.
- The death is in the **warmup**, which the tool marks unmeasured (`lpxprint.py:114`, comment `# the warmup, unmeasured`), so the arm produced no timing at all rather than a lost measured run.
- The descriptor "the face under the operator's floor" has no referent I can find in the tracked tree. "floor" in this repo means the instrument per-call floor (`r11a3/session.log:48`) or the paired-gap rule of 0.4% (`GATE-CHANGELOG.md:55`). Neither is a property of a face.

Finding: HELD on the three checkable facts (rc non-zero, allocation failure, no timing). The label attached to the face is not defined by the record.

## A4 — the session's timing scale vs lpxa1, and the handling

Same library, verified by me and not by the narrative: `lpxprinta1/session.log:3` and `lpxa1/session.log:3` both stamp the wheel so md5 `7d405d81…`; the mlx dist string is identical in both (`lpxprinta1/lpxprint_phi4-mini_FIX.log:3` vs `lpxa1/lpx_phi4-mini.log:7`). Both pairs below are same-face, same-arm, med3 of 3 reps.

My arithmetic:
- phi4 FIX prefill: 216.7 ms (`lpxprint_phi4-mini_FIX.log:693`) vs 160.1 ms (`lpx_phi4-mini.log:2393`) = **+35.4%** (216.7/160.1 = 1.354), denominator = the lpxa1 FIX median.
- phi4 FIX decode: 17.81 ms (`lpxprint_phi4-mini_FIX.log:2157`) vs 15.94 ms (`lpx_phi4-mini.log:3772`, the `B-LPX-DELTA` line; the `RESULT` line at `:3770` prints 15.9) = **+11.7%** (1.117), denominator = the lpxa1 FIX decode median.
- The inflation is not one scale: 1.354 on one leg, 1.117 on the other. On the third face pair the sign reverses: llama31 REF prefill 280.5 (`…_REF.log:1166`) vs 301.1 (`lpx_llama31-8b.log:890`) = **-6.8%**.

Finding, first half: HELD. The session runs at a different scale from lpxa1 on the same .so, and the two named numbers are in the raws at the stated precision.

Finding, second half ("the correct handling was to void the whole timing column rather than accept the one face with both arms in one session"): **not supported as framed**.
- The reason given is a cross-session scale difference. A cross-session band cannot null an in-session paired delta; that is a rule this lane banked against me on this same .so (the cope-check t4108 control rule, fleet memory entry 806). Voiding the llama31 pairs (both arms, one process, one wheel, 03:31:31 → 03:31:48, `lpxprinta1/session.log:162,304`) on cross-session grounds applies exactly the forbidden move.
- The record at the tip does not do what the claim says either: `GATE-CHANGELOG.md:300` keeps and uses both llama31 pairs (the prefill pair to report the sign flip, the decode pair to report -0.41 ms). So "voided the whole column" describes a handling the record never applied; the claim is a re-writing of the ruling, not the ruling.
- What the artifacts do support, from inside the session rather than across sessions: the llama31 prefill pair is unresolvable at 3 reps (within-arm spreads 17.10 ms on REF `…_REF.log:1166` and 6.50 ms on FIX `…_FIX.log:1166`, against a 9.9 ms delta, and in lpxa1 92.50 ms on REF `lpx_llama31-8b.log:890`); the phi4 face has no pair to difference; the llama31 decode pair is +0.41 ms against a 0.41 ms within-arm spread (see A6). Net: the session yields the wiring proof and **no usable timing** — same outcome the claim wants, reached by within-session scatter, not by the cross-session scale.
- And one live contradiction: A4 voids this session's timing column while A6 uses this session's decode timing as one of two corroborating sessions. Both cannot stand; see A6.

## A5 — the 90.55 ms row: struck for the wrong reason, and the FLOPs are 10x off

Source: `evidence/p13-1218/r14a8/phi4_r14a8_run1_REFINSTR.log:379` (`B-REF total=208.83 ms`), `:1877` (`B-INSTR total=216.98 ms`), `:1884` (`B-TABLE LMHEAD_M n=1 serialized=90.5547 ms per_call=90554.70 us`); run2 independent process `phi4_r14a8_run2_REFINSTR.log:1884` (`90.6945 ms`); `session.log:14` (`prompt_tokens=978`); the layer shapes from the same process family (`lpxprint_phi4-mini_REF.log:16-23`: `M=5120 N=978 K=3072`, `M=3072 N=978 K=3072`, `M=16384 N=978 K=3072`, `M=3072 N=978 K=8192`, `dt=14`); the standalone arm `r15a1/phi4_r15_A.log:8` (`per_call=102.6246 ms`).

My arithmetic, from those shapes:
- Prompt length 978, hidden 3072, vocab 200064. Projection = 2 x 978 x 200064 x 3072 = **1.2022e12 FLOP = 1202.2 GFLOP**, not ~120 GFLOP. The claim is low by a factor of 10.0.
- Parameters 200064 x 3072 = 614,596,608 = 614.6 M; in f32 = 2.4584 GB (the record's "2.4 GB class" is right; `harness/f32_logits.py:19`).
- Rest of the step, from the shapes above x 32 layers: 2 x 978 x 3072 x (5120+3072+16384+8192) = 1.9690e11 FLOP/layer, x32 = 6.301 TFLOP. Step total 7.503 TFLOP.
- So the projection's **share of the step's work is 1202.2/7503 = 16.0%**, not 1.6%. His own denominator (~7.4 TFLOP) is right to within 1.4%; the numerator is the broken half. A 16%-of-FLOPs item taking 43% of the step wall is not a contradiction: it only means that op runs at a lower rate than the quantized GEMMs, which is what an f32 projection on a dequantized table should do.
- Share quoted: 90.5547/208.8275 = 43.4% of the REF step wall (his 43% is right); against the printed row sum 216.3049 ms (I re-added the 11 classes: 216.3049) it is 41.9%, which is what the source prints as 42%.
- Implied rate of the row: 1.2022 TFLOP / 90.5547 ms = **13.28 TFLOP/s**. The lane's own standalone measurement of the same op is 11.71 TFLOP/s (1.2022 TFLOP / 102.6246 ms, `r15a1/phi4_r15_A.log:8`). The row is 88% of a banked measurement of that op, i.e. it does not exceed anything this lane has measured.
- The capability number the strike leans on ("above the machine's capability") is not in the record: a scan of every tracked file at the tip for the FLOP-rate token returns **0 hits**. There is no banked capability ceiling to breach.

Alternative reading of the r14a8 row that survives, and it is already banked: LMHEAD_M is the **last wrapped call** of the forward, and this lane measured that class directly — the r13a1 NOC arms came out negative for LMHEAD_M/LMHEAD_C/DEQUANT because their per-call sync drains the whole step's backlog (`GATE-CHANGELOG.md:295`, the final-drain note). A final-drain row is *expected* to be a large fraction of an instrumented step; 43% is the signature, not the anomaly. The row also reproduced at 90.6945 ms in a second process (run2, `:1884`), 0.15% away, so a one-off artifact reading does not fit either.

Finding: **BROKEN as stated** — the load-bearing arithmetic is contradicted by the shapes in the same bank, and the reasoning runs backwards. The *conclusion* (the 90 ms is not removable wall) is sound but must be re-cited, and the honest citation is the ablation, not the FLOPs. The option removes P-1 of the P projected rows of each timed rep (the tool's timed leg is the chunked prompt forward, §A1). Priced from the tree at the lane's own standalone rate for that op (11.71 TFLOP/s, §A5 above): phi4 977 rows = 1.201 TFLOP = 102.6 ms (`lpxa1/lpx_phi4-mini.log` prefill_tokens=978 at `session.log` + the table dims in §A1) against a measured wall delta of **+3.3 ms** (`lpx_phi4-mini.log:3772`); llama31 1021 rows = 1.073 TFLOP = 91.6 ms against **+9.4 ms** (`lpx_llama31-8b.log:6592`); gemma 981 rows x (262144, 2560) = 1.317 TFLOP = 112.4 ms against **+1.7 ms** (`lpx_gemma-4-e4b.log:17`, the table dims from `xfacea1/session.log` `B-XFACE-W32`); nemotron 1.317 TFLOP = 112.4 ms against **+1.4 ms** (`lpx_nemotron-e4b.log:17`). The prompt lengths are the faces' own `B-LPX-PROMPT` lines in `lpxa1` (978/1022/982/982/1005/1022). A block of work the lane prices at 92-112 ms moves the wall by 1.4-9.4 ms on every face that has both a pair and a priced table; qwen35 (+0.2 ms, `lpx_qwen35-4b.log:738`) and llama32 (-0.5 ms, `lpx_llama32-3b.log:5752`) have pairs but no vocab width in the tree, and mistral (rc=1) has neither. That is the falsifier. Note its price: the ablation deltas are themselves inside the rep scatters named under A4, so the surviving statement is "the removed work does not appear in the wall", not "the option is worth 3 ms".

## A6 — the ~2% generation-side cost: the corroboration is not real, and the ruler is not the right one

Source: `lpxa1/lpx_llama31-8b.log:6592` (decode ref 18.47 → fix 18.83, the tool's own `delta=-0.360 ms`) with the reps at `:3301` (REF 18.9/18.5/18.5) and `:6590` (FIX 18.9/18.4/18.8); `lpxprinta1/lpxprint_llama31-8b_REF.log:3664` (18.29/18.56/18.15) and `…_FIX.log:3664` (18.74/18.33/18.70). All 7 faces' decode pairs are in `lpxa1` at the same print class.

The premise the claim concedes is true and I verified it: the option does no different work on that leg. The wrapper slices only when `hidden.shape[1] > 1` (`harness/f32_logits.py:125-130`), and the per-call prints show the same `(1,1,K)` call count in both arms (48 each, my count in §A1). The timed window in the decode leg starts **after** the prompt forward (`lpxprint.py:136-141`), so it times only the 1-row step. There is no work difference, so a real 2% cost would have to be a side effect; the flag costs two dict lookups per call (`harness/f32_logits.py:116-117`) and 0.4 ms/step would need ~10 us of Python per call, three orders of magnitude more.

My arithmetic (medians from the lines above; spread = max-min inside one arm; denominators named). Sign convention, because the source uses the other one: my deltas are (fix - ref), so positive = the fix is slower; the tool's `B-LPX-DELTA` lines print the reverse (phi4 `delta=0.065 ms` = fix faster, `lpx_phi4-mini.log:3772`; llama31 `delta=-0.360 ms` = fix slower, `lpx_llama31-8b.log:6592`).

| pair | med3 delta | min delta | largest within-arm spread |
|---|---|---|---|
| lpxa1 llama31 | +0.30 ms (+1.62% of REF med 18.50) | **-0.10 ms (-0.54%)** | 0.50 ms (2.70% of REF min) |
| lpxprinta1 llama31 | +0.41 ms (+2.24% of REF med 18.29) | +0.18 ms (+0.99% of REF min 18.15) | 0.41 ms (2.26% of REF min) |
| lpxa1 phi4 | -0.10 ms (-0.62%) | 0.00 | 0.30 ms (1.89%) |
| lpxa1 nemotron | +0.90 ms (+3.78%) | +1.00 ms (+4.24%) | 0.40 ms (1.69%) |
| lpxa1 qwen35 | +0.40 ms (+2.22%) | 0.00 | 0.40 ms (2.22%) |
| lpxa1 gemma | 0.00 | 0.00 | 0.70 ms (3.07%) |
| lpxa1 llama32 | -0.20 ms (-1.94%) | -0.10 ms | 0.50 ms (4.95%) |

- Corroboration: the cited face flips sign between estimators in the first session (med +1.62% vs min -0.54%, same six numbers), and in the second session the two arms' rep distributions overlap (REF max 18.56 > FIX min 18.33). Two overlapping n=3 samples with an estimator-dependent sign do not corroborate each other. Across all faces the signs are mixed: 3 slower, 2 faster, 1 flat, 1 unmeasured.
- The only datum in the bank that separates on both estimators is **nemotron** (+3.78% med, +4.24% min, against a 1.69% spread) — one face, one session, never repeated. That is the actual load-bearing row, and the claim does not name it.
- The 0.4% ruler is not a decode floor. It is a banked paired-gap rule from the g3-era cache work (`GATE-CHANGELOG.md:55`: a paired gap <= 0.4% means the delta is not attributable to the change; the same rule re-printed at `:58`, `:62`). It was never derived from a decode step. The decode legs print their own ruler: 1.1-2.7% inside one arm (the table above). The lane also banks a per-step scatter bound of ~1.5 ms on this identical .so before a delta counts as a measurement (fleet memory 806). The deltas in play, 0.30-0.41 ms, sit 4-5x under the recorded within-arm spread and ~4x under the banked bound.
- Cross-session movement on the same face, which the claim also concedes, is 6.84% (llama31 REF prefill 301.1 → 280.5; denominators = the lpxa1 REF medians named under A4) — 3x the delta being defended.

Finding: **BROKEN on "corroborated by two sessions"** and unsupported on the ruler. Direction (a cost this small is not established) is right, but it is right *because* the corroboration fails, not in spite of it; and the veto the record hangs on it ("as built this does not go to the op") needs either the nemotron row repeated with an order swap, or the whole decode-cost claim withdrawn. As built this also collides with A4: this session's timing column is voided there and cited as a corroborating session here.

Falsifier (what would settle it, cheapest first): see the last section.

## A7 — the 783 MB claim: the arithmetic closes, the mechanism does not

Arithmetic first, from the shapes in §A1/§A5: 978 x 200064 x 4 = **782,650,368 B = 782.65 MB** (746.4 MiB) — "783 MB" is right. Fixed path 1 x 200064 x 4 = **800,256 B = 0.800 MB** — right; ratio 244.5x.

The two failures named, and what they are:
- 117 MB: `lpxa1/lpx_mistral-7b.log:612` `Unable to allocate 117440512 bytes`, dying at `lpx_battery.py:53` → `generate.py:461` (the prompt-cache eval). **117,440,512 = 4096 x 7168 x 4 exactly** — a dequant-slab class array. That face's own prompt-time logits are 1079 x 32768 x 4 = **141,426,688 B** (`lpxa1/session.log:36`, prefill_tokens=1079), i.e. **24 MB larger than the allocation that failed**. If the 783 MB-class output were the killer, the logits array would be the first request refused, not the 112 MiB slab behind it.
- 128 bytes: `p132b/capture_result.log:148` and `p132b/r2a1/capture_result.log:154`. That is the ROUND-2 **capture** attempt, a different campaign, run before the option existed in the tree (the option lands at `f577236`). Attributing that death to the unfixed path's prompt-time output is a cross-campaign mix, and a 128-byte refusal is by construction a symptom of a full pool, not of one array's size.
- The failure the claim did not cite is the one that decides it: `lpxprinta1/lpxprint_phi4-mini_FIX.log:148` — an `HSA BlockAllocator alloc failed` at the prefill probe **in the arm that allocates 0.8 MB instead of 783 MB**, plus `:2160` `malloc_failures=1` on an arm that returned rc=0. The fixed path is on the same cliff edge in the same session; the 783 MB does not separate the failing arm from the surviving one.
- What the arms print about residency: REF `lpxprint_phi4-mini_REF.log:205-206` dequant-cache insert_bytes 8,204,058,624, `active_cache_peak` 16,487,466,488 B; mistral `lpx_mistral-7b.log:613-614` `cache_bytes_peak` 8,707,375,104, `active_cache_peak` 16,119,514,112 B — on a 16 GB card. The pressure is 10-21x the logits array, and the record already names it as the dcache class ("the 14.5 GB class", `GATE-CHANGELOG.md:300`; the r14a8 HBM findings at `:299`).

Finding: the sizes **close**; the mechanism **does not**. The unfixed path's extra ~782 MB is a plausible last straw in an already-full pool, but neither named failure matches it in size or in campaign, and the fixed-path failure in the same session is unexplained by the claim. The claim should be re-worded to "the extra ~0.78 GB is one more request into a pool the record shows is already at 16.1-16.5 GB peak" and dropped as an explanation of those two deaths.

## A8 — the KVSET -1.7030 pointer

Line verified: `evidence/p13-1218/r11a3/session.log:58` reads `B-TABLE KVSET n_per_step=64.0 serialized=0.0669 ms (0.24%) floor_corrected=0.0000 ms (the serialized - the floor x n; the floor x n = 27.6541 us x 64.0 = the arithmetic)`. The same row is duplicated in the arm log at `r11a3/phi4_r11a3.log:41360`. The floor used is printed at `r11a3/session.log:48` (27.65 us/call; I recomputed it from the two walls on that line: (27.7845 - 13.4910) ms / 516.9 calls = 27.6524 us, so 27.6541 is the unrounded value, 0.006% from the printed figure).

Arithmetic: 27.6541 us x 64.0 = 1.76986 ms; 0.0669 - 1.76986 = **-1.70296 → -1.7030** ms. Closes exactly, and the printed `0.0000` is a clip at zero, not a measurement.

Publication, checked at both tips:
- At `e10c7f6` the signed string `-1.7030` exists in exactly **one** tracked file: `GATE-CHANGELOG.md:300`, inside the sentence reporting that the row was NOT FOUND. So "never published with its sign anywhere in the tracked tree" is false as worded — the signed value is in the tree, in prose, one line deep.
- The row itself, with the file/line and the arithmetic, landed one commit later: `8ee236e`, `evidence/p13-1218/r11a3/MANIFEST.md:4`. That pointer is now satisfied, and it is satisfied on the current branch tip (which the framing did not know: see Provenance).

Substance the next ruling needs and the claim does not carry: the -1.7030 magnitude is a property of the **uniform floor assumption**, not of the KVSET class, and this lane has since measured that class's own per-call cost twice. `r12a7/session.log:207` prints `cls=KVSET calls=1920 per_step=64.0 per_call_median=1.08 us`, and the wall-delta class gives (13.5976 - 13.5139)/64 = 1.308 us/call; `r13a1/session.log:98` gives the NOC row 27.7474 vs the all-instrumented 27.7490 = 0.0016 ms/step. Against a 1.08-1.31 us floor, the signed row is 0.0669 - (0.069…0.0837) = -0.002…-0.017 ms — two orders smaller than -1.7030. Publishing -1.7030 as "the KVSET class costs less than the floor" is true only against the superseded 27.65 us uniform floor; if it is read as a live row it will mis-price the KV class by ~25x.

Finding: HELD on the line and the arithmetic. BROKEN as worded on "never published" (one changelog line carries the sign at the audited tip), and the record now carries the pointer (`8ee236e`). The next ruling needs the row labelled as uniform-floor-era, not as a live negative cost.

## A9 — the bank counts and every checksum line

Counts, recounted by me: `git show --name-only --pretty=format: e10c7f6 | grep -c .` = **14** files; `f577236` = **12** files (7 face logs + `lpxa1/session.log` + `lpxa1/MANIFEST.md` + `lpx_battery.py` + `lpx_run.sh` + `harness/f32_logits.py` — no `GATE-CHANGELOG.md` in that commit); `e10c7f6` = **14** files (`GATE-CHANGELOG.md` + `lpxprint.py` + `lpxprint_run.sh` + `lpxprinta1/MANIFEST.md` + 4 arm logs + 4 `.dot` + `lpxprinta1/session.log` + `r12a6/MANIFEST.md`). Both counts confirmed, and the `GATE-CHANGELOG.md` absence from `f577236` is the record gap noted at the end of this card.

Checksums, recomputed by me over the tip blobs (md5, the MANIFEST itself excluded, script kept off-repo):

| MANIFEST | checksum lines | ok | mismatch | missing |
|---|---|---|---|---|
| `lpxa1/MANIFEST.md` | 8 | 8 | 0 | 0 |
| `lpxprinta1/MANIFEST.md` | 9 | 9 | 0 | 0 |
| `r12a6/MANIFEST.md` | 26 | 26 | 0 | 0 |
| `r11a3/MANIFEST.md` | 2 | 2 | 0 | 0 |
| `r14a8/MANIFEST.md` | 6 | 6 | 0 | 0 |
| `r15a1/MANIFEST.md` | 4 | 4 | 0 | 0 |
| `xfacea1/MANIFEST.md` | 10 | 10 | 0 | 0 |
| total | **65** | **65** | **0** | **0** |

Re-run at `8ee236e`: identical (65/65), and `git log f577236..8ee236e -- evidence/p13-1218/lpxa1` shows no later edit to that bank, so its pins are still valid at the current tip. Extra check on the same bank: the four `.dot` files in `lpxprinta1` are one 33-byte stub (`digraph { { rank=source; "A"; } }`) and share md5 `24e2183b…`, so "the dot histogram is VOID" is confirmed at the artifact and not only in the narrative.

Finding: HELD. Counted and verified independently, both tips.

## A10 — the two pre-registered thresholds: not a partition, and the 3 ms band is inside the face's own spread

First: **the thresholds are not in the tree.** A scan of every tracked `.log`/`.md`/`.py`/`.sh` at `e10c7f6` and at `8ee236e` for the 3 ms and the 20 ms pre-registration returns 0 hits. The pre-registration exists off-record only, so nothing binds the next round to it.

Exhaustiveness, taking the two bands as given (FIX within 3 ms of REF; FIX 20 ms or more faster): the signed-delta line is left with **two unassigned regions** — faster by more than 3 ms and less than 20 ms, and **any regression beyond 3 ms**. Both are already occupied by recorded data: lpxa1 phi4 prefill delta +3.3 ms better (`lpx_phi4-mini.log:3772`, denominator = the REF median 163.4) sits in the first gap; lpxprinta1 llama31 9.9 ms **worse** (`…_REF.log:1166` med 280.5 vs `…_FIX.log:1166` med 290.4) sits in the second. So the design does not exhaust the outcome space, and the case it will actually meet first is the regression case, which has no verdict attached.

Threshold vs that face's own spread (phi4 prefill, med3 of 3, max-min inside one arm):
- REF 158.7/165.7/163.4 → spread **7.00 ms** = 4.41% of its min (`lpx_phi4-mini.log:514`).
- FIX 163.1/160.1/153.0 → spread **10.10 ms** = 6.60% of its min (`:2393`).
- lpxprinta1 FIX 207.9/228.8/216.7 → spread **20.90 ms** = 10.05% of its min (`lpxprint_phi4-mini_FIX.log:693`).
So the 3 ms parity band is **below the smallest spread that face has ever produced in one arm** (7.00 ms) — it is not above the noise, it is inside it. The 20 ms win threshold clears the two lpxa1 spreads (7.00, 10.10) but sits **below** the 20.90 ms spread printed by the same face's own arm in the next session. Neither band is safely above that face's recorded run-to-run spread at n=3.

Finding: **BROKEN on both properties** — not exhaustive (two dead zones, both already populated), and the parity threshold is under the face's spread while the win threshold is only conditionally over it. Fix for the record, to be written into the tree before the run: three closed bands over the signed delta with the boundary expressed in that face's own measured spread (not a fixed ms), the regression band named, and the arm order swapped with a repeat.

## CHECK LINES (counts only, as ordered)

(i) **The repo's format check as CI runs it.** CI's `check_lint` job (`.github/workflows/build_and_test.yml:20-25`) runs `pre-commit/action@v3.0.1`, i.e. `pre-commit run --all-files`, on the config at `.pre-commit-config.yaml` (check-yaml, clang-format, black, isort, cmake-format). I ran it in a throwaway worktree at `e10c7f6` (no writes to the lane worktree): **rc=1, FAILED**.
- black: 79 files would be reformatted; isort: 66 files; distinct `.py` files needing format work: **79**; clang-format: **6** `.cpp`/`.h` files modified (all under the ROCm backend / the python binding); check-yaml: 0; cmake-format: 0 (passed). **Total 85 files.**
- Of the 79, **21** live under `evidence/p13-1218`, and three are the files this campaign shipped: `harness/f32_logits.py`, `evidence/p13-1218/lpxprint.py`, `evidence/p13-1218/lpx_battery.py`. For the shipped option file the whole diff is the two ROUND-16 print lines (`harness/f32_logits.py:119` = 108 chars, `:139` = 104 chars): black rewrites 11 lines / removes 7, all inside the debug print added at `e368c6d`.
- Consequence: `check_lint` would go red on any PR from this tip, and the offender list includes product code and the shipped wrapper.

(ii) **Identifier scan of the tracked tree at the tip** (all blobs at `e10c7f6`, five families, hit counts only per the public-repo rule):
- personal-path family: **112 hits in 43 files**.
- hostname family: **0**. tailnet-address family: **0**. personal-domain family: **0**. personal-email family: **0**.
- Concentration (recounted): **62** hits in 8 files inside the `lpxa1` bank; **50** hits in 35 files in the rest of `evidence/p13-1218` (the r12/r14/r15/t4110/xface arm logs and their runners, plus **2** hits in the previous card `evidence/p13-1218/cope-1218z.md`); **0** hits outside `evidence/p13-1218`; the `lpxprinta1` bank is **0** (its MANIFEST declares the scrub and the artifacts honour it).
- So the banks' repeated claim "the leak scan 0 hits" holds for four of the five families and **fails** for the personal-path family, and the failure is largest in the bank the audited claims rest on (`lpxa1`).

## What the record is missing that the next ruling will need

1. **A reconciliation of the two prefill prices, and only one of them is cited.** `r15a1/phi4_r15_A.log:8` prices the 978-position projection at 102.6246 ms/call (and its own decomposition says `call 1.99 + sync 101521.48` us, i.e. the number is almost entirely a wait). `lpxa1/lpx_phi4-mini.log:3772` prices the removal of 977 of those 978 rows at 3.3 ms of wall. That is a **31x gap on the same op in the same lane**, unowned by anything in the tree. The shipped option's justification still cites the big number (`harness/f32_logits.py:34-36`, "the round-15 excess: 98.68 ms/call"), and the last ruling moved the prefill target to the GEMM/attention class on the strength of the small number. Whichever way the next ruling goes, it needs an arm that prices the projection with the model's own dcache state and the model's own wrapper, not a standalone call holding the table.
2. **No op/launch count in lpxprinta1 at all.** The dot export ran after the eval and produced four 33-byte stubs (verified in §A9), so the session proves the shapes and nothing else. The "the work reduction is real but small" reading rests on the wall alone, which A4 voids. The prefill-side reality test the record is waiting for has no counted-launch evidence to build on from this session.
3. **No in-tree copy of the next round's decision rule.** The 3 ms / 20 ms thresholds return 0 hits across the whole tracked tree (§A10), so the next round will again be pre-registered in chat and judged after the fact. It also needs the boundary expressed in the face's own measured spread, plus a named regression band, or it will meet a 9.9 ms-worse result with no verdict to apply.
4. **A decode scatter ruler.** Not one LPX row prints a within-arm spread or a repeat/order-swap arm; the only rulers in the lane are the instrument floor (`r11a3/session.log:48`) and the g3-era 0.4% paired-gap rule (`GATE-CHANGELOG.md:55`), neither of which is a decode-step scatter (§A6). The decode veto that currently blocks the lever has no floor of its own in the tree.
5. **The mistral face still has no number.** `lpxa1/session.log:34` rc=1, its arm log ends at the allocator stats (`lpx_mistral-7b.log:612-614`), and nothing at either tip re-runs it. Six faces, not seven, carry the battery claims.
6. **No changelog row for the graded battery.** `f577236` carries 12 files and no `GATE-CHANGELOG.md` (§A9); the changelog goes ROUND 15 (line 299) → ROUND 16 (line 300). Every lpxa1 number the claims use exists in the tree only as raws plus commit-message prose, and the running record itself carries none of them.
7. **One scrub policy, applied.** `lpxprinta1` is scrubbed, `lpxa1` and 34 other files are not (§check line ii), and the banks' own text claims a clean scan. The public tree needs one stated rule and a back-scrub, or the claim and the artifact will keep disagreeing in front of reviewers.
8. **A lint state for the lane branch.** 85 files fail the CI format check at this tip, six of them product C++, and the shipped option file is one of the 79 Python offenders (§check line i). Any "ready to present to the operator" statement about this branch has to carry that.
9. **The uniform-floor era needs closing out.** The signed KVSET row (A8) is valid only against the 27.65 us uniform floor that `r12a7`/`r13a1` measured down to ~1.1-1.3 us/call for that class. The record publishes the signed value without that boundary, so the next reader will price the KV class off a number the lane has already superseded.

## The single cheapest test that would settle the weakest claim

Weakest claim that still needs data: **A6** — the ~2% generation-side cost that currently vetoes the lever. A5, A7, A8, A9, A10 are settled by arithmetic and source reads already in the tree; A4 and A6 turn on a scatter question, and of those, A6 is the one that decides whether the option goes to the op at all.

Test (no build, no new tool, one process, one wheel, one face): the decode leg only, both arms, **10 paired reps each in swapped order** (REF FIX FIX REF …), plus **one null arm** with the flag forced equal in both passes to price the flag read itself. Publish, per arm, the 10 walls, the median, the min and the max-min spread; publish the per-rep paired delta and the sign count out of 10. Decision, written before the run: the cost is real only if the paired delta keeps one sign in at least 9 of 10 pairs **and** its median exceeds that face's own within-arm spread (the recorded 0.20-0.50 ms / 1.1-2.7%); otherwise the decode-cost claim is withdrawn and nemotron's single row (`lpxa1/lpx_nemotron-e4b.log:11,15`) becomes the one open item instead of a corroboration.

Cost: raise one constant in `evidence/p13-1218/lpxprint.py:142` (`for i in range(3)`) and add the null-arm line; GPU time ~10-15 s per face on the recorded decode prices (the whole 8-warmup + 3-rep decode leg ran inside 3.2 s wall-to-wall, `lpxprinta1/session.log:302 → :445`). **About 15 card minutes** end to end, edit, run, and read the two prints.

## ADDENDUM — the branch moved twice while this audit ran (my own reads, not the narrative)

`origin/gdn-fused` went `e10c7f6` → `8ee236e` → `df3dd32` (ROUND 17) → `088fd25` (ROUND 18) during this session. The verdict above is unchanged: it judges the rulings as they stood at `e10c7f6`. Two things at the new tip do bear on the operator's next move, so I read the raws rather than the row text:

1. **The A8 pointer is closed.** `8ee236e` adds `evidence/p13-1218/r11a3/MANIFEST.md:4` with the signed row and the arithmetic; the checksums still verify there (65/65, §A9).
2. **The A6 settling test is already half-banked.** `evidence/p13-1218/lpx17b1/` runs the three-arm control this card asked for — variant A unpatched, B patched with the flag off (the null arm), C patched with the flag on — on the llama31 decode leg, 3 rounds x 5 reps, every arm printing the same stream sha `cdf16f3eb80dcb59` (`lpx17b1/session.log`, the `B-L17B-RESULT` lines), the prompt forward outside the timed region (`B-L17B-PROMPT`, `lpx17b1/session.log`). My own arithmetic on those 9 rows:
   - round medians: A 18.29 / 18.38 / 18.45 (mean 18.37); B 18.46 / 18.51 / 18.46 (mean 18.48); C 18.57 / 18.50 / 18.66 (mean 18.58); denominators = the A mean.
   - C-A = +0.28 / +0.12 / +0.21 ms (mean **+1.11%** of A); B-A = +0.17 / +0.13 / +0.01 ms (mean **+0.56%**). So about half of what the audited round called the option's decode cost is the wrapper being installed at all, not the flag branch; the branch's own share is +0.10 ms = +0.5%.
   - the arms' own rep spreads run 0.14-1.42 ms (median 0.49); A's round-1 spread is **1.42 ms** = 8.18% of its min — 7x the 0.20 ms effect being measured. The ordering C > A holds in all three rounds; C > B breaks in round 2 (18.50 vs 18.51) and B > A collapses in round 3 (+0.01 ms).
   - Reading: on this face the whole flag-on cost is ~1% and its flag-specific part is ~0.5%, i.e. inside a single arm's rep scatter. That kills the ~2% figure as a property of the option's work on the decode leg, and it retires the "two sessions corroborate" framing for good.
   - What is still missing after 17B: the same three-arm control on the two faces the audited round named as the consistent negatives — nemotron (`lpxa1/lpx_nemotron-e4b.log:11,15`, the only row that separated on both estimators at the audited tip) and qwen35 (`lpx_qwen35-4b.log:372,736`). One 17B-shaped session on nemotron is the residual cheapest test, ~15 card minutes at the same cost class.
3. **Still open at the new tip:** the mistral face (rc=1, no re-run banked), the in-tree copy of the next round's thresholds (the ROUND 17/18 pre-registrations are now in the tree, which closes record gap 3 going forward), and the 85-file format-check failure at the audited tip (I did not re-run the check at `088fd25`; the audited count stands as reported).
