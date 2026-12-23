VERDICT: BROKEN
The valid raw results still support NOT MET and HOLD. RULING-4376 is not sound as written: B1 and B2 do not isolate a licensed residency effect, B3 mixes same-session and cross-session prices, B4 equates different faces, B5 mistakes a trend for a plateau, B6 mislabels the C13 citation and overstates a reversal, B7 contains a wrong percentage and gap, and B8 leaves read and replication gaps. RULING-4377 later corrects the counter scope and C13 citation, but it does not close B1, B5, B7, or B8.

Audit basis: read-only inspection of the requested R257b bank at 03478e039d1de944af231507a9ec045a89bfee9e and the earlier R255 banks at b958a89f4bdce6b9422b174eb7a49bb8b56f3e11, with source and the later RULING-4377/R258 record read at 29553072db7958b94c2f39d1e33ed3eee0fd94c2. Independent fresh-archive MD5 checks returned 43 OK / 0 FAILED for the R257b bank at 03478e0 and 133 OK / 0 FAILED for the R255 bank at b958a89f. No GPU run, build, product-code change, anchor change, vLLM touch, decode change, or PR move was made for this audit; the only commit is this content card and its manifest entry.

Denominator: the frozen Phi-4-mini reference supplies 978 tokens at 9,609.1 tok/s. Parity wall = 101.778522442 ms; the exact 80 per cent line = 127.223153053 ms. These are fixed-anchor audit calculations, not an anchor re-point or re-investigation.

Operator's bar, quoted: 80 per cent of the reference on prefill for every face is the pull-request gate; the goal is above 100 per cent; decode stays frozen; no precision trades; card time needs no tap. Staked exclusions: the frozen anchors, vLLM, the decode leg, and PR #14's merge.

## B1 - the 46.34 ms pair: ARITHMETIC REPRODUCES; POINT CLAIM NOT LICENSED
- Source: `evidence/p13-1218/r257-residency-instrument/r257-attempt1/R257-MAX.json`, `R257-DEFAULT.json`, and `R257-BASELINE.json`, fields `start_iso`, `end_iso`, `walls_ms`, `median_ms`, and `r255_repetitions`; the banked S1 median from `r255-candidate-state/r255b-attempt1/S1-1.json` through `S1-4.json`.
- Finding: the arms ran sequentially in one session, MAX first at 13:59:38Z, DEFAULT second at 14:01:19Z, and BASELINE third at 14:03:00Z, with one process per arm and no rotated replication. MAX median = 174.601230770 ms and BASELINE median = 128.259311896 ms, so MAX minus BASELINE = 46.341918875 ms. Against the banked S1 median 127.716698567 ms, the cross-session difference = 46.884532203 ms. DEFAULT minus BASELINE = 39.991871221 ms in-session, while DEFAULT minus the banked median = 40.534484549 ms.
- Finding: the final `peak_after_bytes` difference is 1,308,688,576 B = 1.308688576 GB, so the displayed 1.309 GB arithmetic reproduces. The 35.410960 ms/GB quotient is arithmetic only; the later counter read defines `peak_after_bytes` as an allocator high-water sample, not `cache_bytes_peak`, so it is not a licensed memory-for-time rate.
- Finding: “paired, same session” is a sequential same-session contrast, not a rotated pair. The 46.34 ms figure must be labelled ORDER-BOUND / RANGE_REQUIRED until rotation and replication land; it is not a licensed point estimate. The “largest single effect this lane has ever measured” superlative also needs a lane-wide comparison, not just this three-arm bank.

## B2 - attribution: A CONFIGURATION BUNDLE, WITH NO OBSERVED SCRATCH CONFOUND
- Source: `mlx/backend/rocm/quantized/qmm.hip:992-1057`, `:1109-1117`, and `:4425-4527`; the three R257b JSON files’ `cap`, `effective_cap`, `hits`, `inserts`, `evictions`, `resident_entries`, and scratch fields.
- Finding: the environment override sets `dequant_cache_env_override()`, returns the initial cap in `dequant_cache_cap_active()`, and returns immediately in `dequant_cache_cap_grow()`. MAX_BYTES=1 therefore changes both retained-cache behavior and growth policy. The main path still requires `cache_cap > 0 && cache_max_bytes > 0`; MAX_BYTES=1 does not bypass that branch, but the insertion condition `entry_bytes <= cache_max_bytes` leaves no retained entries.
- Finding: `dequant_cache_scratch_needed()` returns false when the override is set, so a scratch-path branch exists. In this measured face, however, MAX, DEFAULT, and BASELINE all report `scratch_uses=0`, `scratch_pool_bytes=0`, and `scratch_bytes_peak=0`; scratch-path selection is not an observed confound in this run.
- Finding: “residency is worth 46.34 ms” is not licensed as an isolated causal effect. The defensible label is a one-byte-override cache-state bundle, with cap retention and growth policy changed together. A clean attribution needs same growth policy and same scratch state, or an explicit bundle label.

## B3 - churn pricing: CHURN SUPPORTED; PRICE AND COUNTER SCOPE CORRECTED
- Source: `r257-attempt1/R257-DEFAULT.json` and `R257-DEFAULT.log`; `qmm.hip:4486-4505`; the later `r258-state-uniform/R258C-COUNTER-READ.md`.
- Finding: every steady DEFAULT repetition has per-repetition deltas hits=0, inserts=125, evictions=125, resident_entries=42, resident_bytes=2,095,054,848, and cache_peak=2,246,049,792. The whole-process exit dump instead reads hits=0, inserts=1503, lru_evictions=1462, resident_entries=41, and resident_bytes=2,063,597,568. These are different counter scopes and both must travel together.
- Finding: the source skips insertion only when `entry_bytes > cache_max_bytes`; it does not make every entry non-resident. The 42 resident entries refute the proposed NO-CACHE interpretation, while zero steady hits with equal inserts and evictions supports bounded LRU churn. Larger entries can be skipped without making the whole arm no-cache.
- Finding: the churn label is supported for the steady window, but “churn costs 40.53 ms” is the cross-session comparison. The same-session DEFAULT-versus-BASELINE delta is 39.991871 ms, and growth policy also differs between those arms. The price is therefore not a pure cap-size effect.

## B4 - over-cap lead: CROSS-FACE CONTEXT, NOT A MEASURED PRICE
- Source: `evidence/p13-1218/lpxb3/llama31-8b.json` and `mistral-7b.json`; `evidence/p13-1218/llama31-a2/llama31-8b.json`; the R257b graded-wheel files.
- Finding: the register’s llama31 and mistral rows use wheel 7f741814096164ab1883328c11882965, prompt counts 1022 and 1079, initial caps 3,052,404,736 and 3,165,126,656 B, and effective cap 8,589,934,592 B. Their completed reps carry hits=0 and 219 inserts/evictions; the failed rep is truncated. The R257b face uses wheel 2c9dfd4e5611b5defd39e3d745d4c95d and 978 prompt tokens; MAX has zero retained entries, DEFAULT has 42 at a 2 GiB cap, and BASELINE has 125 at a 6.272581632 GB effective cap. The working sets, caps, wheels, and prompt shapes are not equivalent.
- Finding: the lpxb3 rows also carry `complete=false`, `valid=false`, `counter_layout_valid=false`, and a 117,440,512 B allocation error. The later llama31-a2 bank completes 20 reps with hits=0, inserts=219, evictions=219, `complete=true`, `valid=true`, and zero allocation errors. Allocation death is therefore a separate, non-universal condition, not a property shared by every over-cap run.
- Finding: the 219/219 counters support a churn-class lead on those faces, but the 40.53 ms or 39.991871 ms phi4 contrast cannot price them. The correct label is CROSS_FACE_CONTEXT / UNPRICED until a same-face, same-wheel, same-prompt, same-cap measurement exists.

## B5 - mixed-state median: MIXTURE SUPPORTED; PLATEAU NOT PROVEN
- Source: `r255-candidate-state/r255b-attempt1/S2.json` and `r257-attempt1/R257-BASELINE.json`, raw `walls_ms` and `r255_repetitions`.
- Finding: S2 has 27 walls with median 130.180082051 ms. Excluding the first wall leaves 26 walls with median 130.401842063 ms; the first wall is 121.794319013 ms and first-minus-rest = -8.607523050 ms. The OLS slope is +0.193818598 ms/rep over all 27 walls and +0.146044719 ms/rep after the first, while the resident bytes and peak footprint are flat after the early reps. This is a step with residual drift, not proof of a state-uniform plateau.
- Finding: BASELINE has two fast walls 115.067792824 and 117.007654859 ms, followed by 130.073787179 and 138.833236881 ms. Its first-two mean is 116.037723841 ms and the remaining median is 129.305533133 ms, so the nine-repetition median does mix regimes. That supports the mixture finding, not the claim that more repetitions make the median a plateau.
- Finding: B5’s “state-uniform plateau” and “with enough repetitions the median becomes the plateau” are not supported. The correct label is NONSTATIONARY / RESIDUAL_DRIFT_UNRESOLVED, with R258a required to test the protocol artifact.

## B6 - C13 reversal: SCOPE REFINEMENT AND CITATION CORRECTION, NOT A VERIFIED SIGN REVERSAL
- Source: RULING-4376 item (3); `evidence/p13-1218/r197-accumulation-order/RULING-4275.md` items 1-2; the R257b raw counters.
- Finding: RULING-4376 quotes the corollary as “make the cache hit” is a memory purchase… hits=0 is the memory budget telling us the full-width copy cannot live. The original 12-18 corollary text is not present in the audited bank; that quotation is the later ruling’s text.
- Finding: the banked C13 rule is different. RULING-4275 records the operator line “Llamacpp can do it bit wise exact so rejected” and states that C13 bars narrowing precision to buy speed, with the 12-18 amendment barring widening it for the same purpose. C13 is a precision/bit-exactness gate, not the quoted cache-hit corollary.
- Finding: the measured phi4 face fits the cache and reaches steady hits=125, whereas the quoted corollary concerns faces whose full-width set exceeds the cap. The result refines the corollary’s scope; it does not reverse its sign on the over-cap faces. The correct label is SCOPE_REFINEMENT / CITATION_CORRECTION. The 35.4 ms/GB rate is also struck as a licensed trade because it mixes the allocator sample with cache accounting; the later counter read leaves the honest rate unknown.

## B7 - verdict arithmetic: ONE MATERIAL PERCENTAGE/GAP ERROR
- Formula: rate = 978 / (wall_ms / 1000); per cent = rate / 9609.1 × 100.
- Finding: 128.259311896 ms = 79.353710025 per cent, so the published 79.35 is correct. 174.601230770 ms = 58.291984537 per cent and 168.251183117 ms = 60.492009956 per cent, so those published figures also reproduce.
- Finding: 130.401842063 ms = 78.049911590 per cent, not 78.18. The 78.182868561 per cent figure belongs to the full S2 median 130.180082051 ms. The exact line misses are 3.178689010 ms for the 130.401842063 ms series and 2.956928998 ms for the full S2 median; the ruling’s 2.96 ms belongs to the latter.
- Finding: 127.716698567 ms = 79.690849814 per cent. The exact parity and line are 101.778522442 and 127.223153053 ms, matching the published rounded values. The quoted 0.493499 ms gate miss is the rounded-line calculation; the exact-denominator gap is 0.493545515 ms. RULING-4377’s final gate line repeats the 130.4018 ms = 78.1829 per cent error, so the correction remains owed.

## B8 - R258 design: READ COVERAGE AND ROTATION ARE NOT SUFFICIENT
- Source: RULING-4376’s ordered R258; later `evidence/p13-1218/r258-state-uniform/BRIEF-R258.md` and RULING-4377; standing rotated-method rule at `GATE-CHANGELOG.md:88`.
- Finding: the original R258a reads overlap. The 127.5-133 ms band and “within 3 ms of 127.7 ms” overlap, with no priority or fall-through for an outcome satisfying both. The later A/B version still lacks an explicit regression branch for B faster than A or for an intermediate same-sign difference; “outside both bands” should not silently become the denominator verdict.
- Finding: R258b’s reads leave uncovered combinations, including a median within 3 ms with evictions>0, a median at least 10 ms slower with evictions=0, a faster median, and hits=125 with other counter divergence. A named UNJUDGED / DESIGN_GAP fall-through with counters is required. The fixed-cap arm also changes the initial max as well as growth, so “growth policy is load-bearing” is not an isolated causal label.
- Finding: the original one-process-per-arm design cannot license a 46 ms point claim. Two rotated rounds give only n=2 per arm and can identify ORDER-BOUND, but do not supply the standing rotated n>=5 method or an uncertainty estimate. The later five-pair R258d improves replication but explicitly remains a measurement-environment finding, not a product gain; it does not retroactively license RULING-4376’s point claim.
- Required correction: pre-register mutually exclusive reads, explicit regression and counter-divergence branches, rotated replication, and a range/uncertainty publication rule before treating any 46 ms figure as more than ORDER-BOUND context.

## Required corrections
- B1: label the 46.34 ms and 46.88 ms comparisons as same-session sequential and cross-session observations; withhold a point claim pending rotated replication.
- B2: call the contrast a cache-state bundle and record that scratch use was zero in all three arms.
- B3: use 39.991871 ms for the same-session churn contrast and keep 40.534485 ms labelled cross-session; quote steady deltas beside the whole-process dump.
- B4: keep the over-cap result as cross-face context, not a measured price; preserve the later no-death completion as a counterexample to a universal allocation-death claim.
- B5/B7: use 130.401842063 ms = 78.049911590 per cent and a 3.178689010 ms line miss; reserve 130.180082051 ms = 78.182868561 per cent and 2.956928998 ms for the full S2 median.
- B6: cite C13 as the precision rule, call the cache corollary a scope refinement, and do not publish the 35.4 ms/GB rate as a licensed trade.
- B8: repair read coverage and require rotated replication before any point claim; no R258 run was launched by this audit.

## Check lines
- R257b bank at 03478e0: 43 OK, 0 FAILED, rc=0 in a fresh archive.
- R255 bank at b958a89f: 133 OK, 0 FAILED, rc=0 in a fresh archive.
- Card line-wrap: rc=0, 0 hits. Identifier scan: 0 hits.
- No builds, GPU runs, anchor changes, vLLM changes, decode changes, or PR moves were made by this audit.
