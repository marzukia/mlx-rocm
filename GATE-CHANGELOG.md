# Gate change log

Every change to the gate — battery text, scenarios, thresholds, gauntlet list, gate code — is recorded here with the order that caused it. A gate change without a log entry and a re-lock is a moved goal post and is a gate violation.

## v1 (2026-12-07, state: pending op tap)

| change | cause |
|---|---|
| identity generation 512 → 1024 tokens | op order: "Change the gate to ensure degeneracy at longer outputs like 968 are captured too" |
| low-diversity collapse detector (<20% unique over the window) | same op order — periodic degeneracy (the 107:1 class) must be caught without an 8-in-a-row run |
| GATE-M manifest gate (kernel inventory + driver block; unparsable = FAIL, NO MERGE) | op order: "Not a status note a FAIL - NO MERGE" |
| identity prompt framed per model chat flag | first-run evidence: instruct models degenerate on raw long-form prose (gate1 failure mode, T1) |
| s07 scenario rewritten (story → pure arithmetic) | first-run evidence: six models gave six different wrong answers (4, 1, 7, 7, 5, 7) = defective item |
| scenario budget 128 → 512 + special-token strip | first-run evidence: qwen3 thinking phase ate the budget; detokenizer left a special token in the exact-match text |
| **GATE1 length ladder: identity test runs at 128 tokens AND full length (~970), each with its own stream pin, both bind** | op order: "What about the 128 and 1024 token tests to make sure no degeneration" - length-dependent degeneracy (T1: 128 clean / 965 degenerate) is now standing gate coverage, not a one-off diagnostic |
| **Gauntlet floor raised to >=3B (op order: "Can our model gauntlet be 3b or bigger")**: dropped qwen25-0.5b, llama32-1b, qwen3-1.7b, gemma2-2b - six models remain (llama32-3b, phi4-mini, qwen3-4b, mistral-7b, llama31-8b, gemma2-9b). Sub-3B parity probes cancelled except qwen3-4b (in-gauntlet) |
| **Serial test execution (op order: "Just do the tests serially")**: all GPU test runs queue one-at-a-time on the box - parity probes, fix re-tests, full gauntlet; no concurrent GPU load |
| s10 reworded: false-world-knowledge premise -> "In this story, all cats like fish. Whiskers is a cat. Does Whiskers like fish?" (run-2 evidence: 4 models argued with the premise) |
| scenario budget 512 -> 1024, uniform for all models (qwen3-4b s09: thinking still eats 512) |
| **v1 FLOOR (op 12-07, "Option A" + "make sure all the models can pass it with temp=0 first")** | s01 17x23 -> 7+8 (15); s02 148/4 -> 12/4 (3); s07 -> 9-4 (5); s04 one-word constraint — two-digit arithmetic and open-ended phrasing are above the 0.5B floor; s03/s05-s10 unchanged. GATE3 binds 10/10 on ALL ten models. VALIDATION RULE: all ten models must pass the floored set at temp=0 (greedy) BEFORE the gate activates; a post-fix miss is settled by the parity arm (model weakness -> question floored further, logged; backend defect -> fix) |
| tracer = rocprof-sys 1.3.0 bundle (rocprofv3 absent on the box; v1/v2 broken on this GPU class) | box constraint; worker commits b535733 + cf29fe9, retro-approved by the orchestrator |
| GATE3 binding: 10/10 on ALL ten models (op chose Option A, 12-07) | supersedes the "capability model only" proposal; exemption dead |

Activation: the op's tap commit flips `gate_lock.json` state to `active` and regenerates the gate hashes (this commit's tree is the frozen definition).

## v1.1 (2026-12-07, state: pending op tap)

| change | cause |
|---|---|
| **s09 correct reasoning parser (op 12-07, cloudy relay): per-model `thinking` in gauntlet.json (none x5, free x1 = qwen3-4b); exact-kind scenarios grade the ANSWER SEGMENT, contains-kind keep full-text matching. PRE-REGISTERED RULE (fixed before the first graded run; model-agnostic, expected-value-free): free-text thinking = answer is the FIRST non-empty line of the output (verified on 1024-token s01+s09 outputs: qwen3-4b emits the answer before trailing verification reasoning); tag-based = strip through the last close tag. Same function in run.py gate3 + llama_arm.py (the parity arm grades identically - the both-arms-fail s09 verdict was under raw-stream grading and is re-adjudicated under this parser)** | op ruling: NOT reword, NOT thinking-off - the gate grades the answer part of a thinking model's output; pre-registration is the gate (a rule fitted to the observed answer after the fact is F1-class); byte-identity gate: the 5 non-thinking models + all contains-kind rows grade unchanged |

## v1.1.1 (2026-12-07, state: pending op tap)

| change | cause |
|---|---|
| **s09 parser rule refinement (free-text form)**: strip a leading span-tagged thinking block before taking the first non-empty line as the answer. Re-registered BEFORE the next graded run (v1.1 rule failed s09 in rerun7 pass1 21:09Z: the chat template makes qwen3-4b open the span before the answer - first non-empty line = the whole think block, not the answer). Rule stays expected-value-free; tag-based branch unchanged; byte-identical in both arms | rerun7 pass1 evidence (s09 graded FAIL under v1.1, output opens with the span under the chat template); pre-registration discipline preserved - the refined rule is banked here before any graded run uses it. ONE pre-registration break, documented per cloudy ruling 12-07: v1.1 was pre-registered before its first graded run and failed at that run - the chat template beat the rule (span opens before the answer), not a fitted-after; this v1.1.1 is the re-registration |

## v1.1.2 (2026-12-08, state: pending op tap)

| change | cause |
|---|---|
| **s09 parser second delimiter form (cloudy order 12-08)**: the free-text branch now also strips a leading `[Start thinking]` ... `[End thinking]` block (llama.cpp raw form - the GGUF carries no chat template, so the engine emits the raw Qwen3 delimiters) before taking the first non-empty line as the answer. The span path is byte-for-byte v1.1.1: span-form output takes the exact old branch, so a v1.1.2 run must reproduce the MLX arm 10/10 byte-identically. Same function in run.py + llama_arm.py (both arms grade identically) | parity-arm re-adjudication evidence (12-08, qwen3-4b under v1.1.1): MLX arm (chat template, span form) passed s09, llama arm FAILED it - its output opens with `[Start thinking]`, a second delimiter form the v1.1.1 span strip does not fire on. A delimiter-form difference, not a model-class miss. PRE-REGISTERED before the first graded parity run with it (the parity s09 re-run is staged on CPU after speed6, cloudy order) |

## v1.2 image gate v0 (op order 12-08 via cloudy; PRE-REGISTERED before the first graded run)

| change | cause |
|---|---|
| **Image gate (GATE3 rows img01-img05, 5 synthetic fixed images)**: v01 3 red circles on white / q "How many red circles are in the image?" contains `3`; v02 2x2 squares TL blue, TR green, BL red, BR yellow / q "What color is the bottom-right square?" contains `yellow`; v03 text GATE42 black on white / q "What code is written in the image?" exact `GATE42`; v04 5 black stars on white / q "How many stars are in the image?" contains `5`; v05 2 black triangles on white / q "How many triangles are in the image?" contains `2`. Images = PIL-drawn 512px RGB, deterministic (fixed geometry/colors/font, no randomness), committed at harness/battery/images/ with renderer harness/battery/make_images.py (rendered with Pillow 11.1.0). MD5 (the gate definition includes the bytes): v01 784e8aba1b4fbf2b1ef2d767f3745826, v02 d016345dd4848400d772913ebdde7567, v03 fe667993afb339167f11102d3c75b0d0, v04 39bd5332cf9e0121e8ca11c2dcdf16e6, v05 afe164dc3683410343e9dd18bb853474 | op order 12-08: "the op wants image tests" - 5 synthetic fixed images, pre-registered here BEFORE the first graded run (same discipline as the parser). Scope: the image rows run on the two multimodal models only (gemma-4-e4b, qwen35-4b, mm=true); every other model carries recorded SKIP rows (not FAILs) - the gate cannot bind what the model class does not take. Skipped rows are excluded from the score denominator; GATE3 passes when every non-skipped row passes. |
| **Image-gate engine gap, recorded (not a FAIL)**: the MLX arm loads the mm models WITHOUT the vision tower in this build - gemma4.py / qwen3_5.py sanitize() skip the vision_tower / model.visual weight keys, and the processor registry carries no gemma4/qwen3_5 processor (verified on-box 12-08: loaded gemma-4 model has no vision_tower attribute). Image rows therefore grade "not-run (engine gap)" on the MLX arm until the vision path lands; the gate definition (images + questions + md5s) is frozen NOW so the first graded run is the same rule later. Parity arm: llama.cpp + mmproj carries the image gate where an mmproj exists in the gguf repo (nvidia Nemotron repo has mmproj-BF16; unsloth repos checked at run time) - no mmproj = text-only parity + recorded gap (cloudy order) | evidence: mlx_lm.models.gemma4.Model.__init__ builds language_model only; sanitize() drops vision_tower/multi_modal_projector/vision_embedder keys; mlx_lm/processors registry = {muse_spark} only; on-box load of gemma-4-e4b-it-4bit: has vision_tower = False (12-08) |

## v1.2.1 gauntlet model expansion 6 -> 7 (op order 12-08 via cloudy; PRE-REGISTERED before the first graded 7-model run)

| change | cause |
|---|---|
| **Model list 6 -> 7**: OUT gemma2-9b, qwen3-4b; IN gemma-4-e4b-it (google/gemma-4-E4B-it, mlx-community/gemma-4-e4b-it-4bit, mm=true), qwen35-4b (Qwen/Qwen3.5-4B, mlx-community/Qwen3.5-4B-4bit, mm=true, thinking=free - Qwen3-family thinking form), nemotron-e4b (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB, text-only per the order: BF16 source nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 converted via mlx_lm.convert -q 4bit, mm=false). Kept: llama32-3b, phi4-mini, mistral-7b, llama31-8b. Local model dirs on neon (/home/andryo/models/...) are the mlx sources for the 12-08 adds | op order 12-08 verbatim scope. Model file md5 in the manifests: model_dir_md5 already rglobs ALL files of the model dir (verified 12-08, no code change) - the converted Nemotron 4bit dir gets the same full-file md5 treatment. Thinking configs are model-class metadata (qwen35 = free per Qwen3-family form; the parser rule itself is unchanged and expected-value-free) |

## Guard wave (op order 12-07: "dispatch adversarial review ... tell me if it's missing any additional integrity guards")

| change | cause |
|---|---|
| Lock v2: canonical target set (adds arm, build.sh, changelog, DESIGN.md), tap binding (lock must equal the tap commit's copy), pins covered + hashed, no no-op "PASS" pre-activation ("NOT CHECKED") | review F1/F2/F8 (run 3939) |
| pin/baseline setting = operator act (OP_APPROVAL env required, exit 2) + speed-baseline writer with schema (decode+prefill tok/s, commit, clock, op ref) | review F1 |
| GATE2: baseline validated, ±5% band BOTH ways incl. prefill, unbound post-activation = FAIL, clock state sampled into result + manifest + baseline | review F3 |
| row-count assertions (expected verdicts per model×gate; short count = FAIL "incomplete run"), empty model list = hard stop, judged-empty = no pass | review F6 |
| bound-state markers on every gate line ([pin: ...] / [baseline: ...] / GATE-M SKIPPED) | review F7 |
| pr_evidence: fail-closed (no PR = exit 2), machine line (commit + report-md5 + manifests-md5 + dirty), venv python explicit, run-uuid out dir | review F5/F13 |
| parity arm: under the lock, params from gauntlet.json, gguf md5 + llama-cli version recorded, temp files out of the tree | review F8 |
| battery schema validation on load (kind, expected, unique ids); early-stop notes (diverse short = noted, not failed); model HF revision in manifest; dead prefill_tokens key removed | review F14/F15/F16/F9 |

Findings (full): https://drop.junkyard.sh/a42016cf73669b7c43831981.html

## v1.1.3 (2026-12-08, state: pending op tap)

| change | cause |
|---|---|
| **s09 parser third form (plain free-text = LAST line, cloudy ruling 12-08)**: for free-text thinking models whose output carries NO delimiter form (no think span, no [Start thinking] block - the qwen3.5-4b "Thinking Process:" prose class), the answer = the LAST non-empty line of the output (thinking occupies the preceding lines). The span path and the raw path stay byte-for-byte v1.1.2 (first line of the remainder after stripping the leading block). Same function in run.py + llama_arm.py (both arms grade identically) | qwen35-4b s09 graded FAIL under v1.1.2 in rerun9 pass1+pass2 (9/10): the output opens "Thinking Process: 1. **Analyze the Request:** ..." - a third, delimiter-less thinking form the v1.1.2 first-line rule grades on the literal thinking header. HONEST BREAK RECORD (cloudy ruling 12-08): new model, new format, rule registered AFTER its first graded pass - the rerun9 record keeps s09 graded-FAIL under v1.1.2; the re-grade under v1.1.3 rides the next full run after the (b) fix. Parity arm carries the same v1.1.3 form for Qwen3.5 output |

## v1.2.2 slice recording (op order 12-08, second order: "nothing longer than 15 minutes")

| change | cause |
|---|---|
| **Per-model slice artifact**: the moment a model completes, its gate1/gate2/gate3 rows are appended to `<out>/slices.jsonl` and one SLICE-DONE line is printed (stdout, flushed). Reporting artifact only - no gate logic, threshold, or verdict change (report.md and GATE-COMPLETE untouched) | op order 12-08 (second): incremental per-model reporting, no batched end-of-pass reports; a slice is one model (~12 min wall at low clocks) |

## v1.3 identity gen_tokens 1024 -> 512 (op order 12-08 via cloudy ruling; PRE-REGISTERED before the first 512 run)

| change | cause |
|---|---|
| **identity ladder generation: identity_gen_tokens 1024 -> 512 (both rungs, id128 + idfull; gauntlet.json only). gate2 speed-measure gen_tokens stays 512 (unchanged); scenario budget scenario_max_tokens stays 1024 (unchanged). Effective from the NEXT full run (the post-(b)-fix 2-pass) - both passes 512. The rerun9 1024 data stays on the record as characterization, not baseline** | op order 12-08 (cloudy) verbatim: "identity gen_tokens 1024 -> 512 (both ladder rungs), changelog v1.3 citing the order, effective from the NEXT full run (post-(b)-fix) - both passes 512, scenario budget stays 1024, rerun9's 1024 data stays on the record as characterization" |

## v0.1 image gate (img03 grade form, op ruling 12-08 via cloudy; PRE-REGISTERED before the first re-graded run)

| change | cause |
|---|---|
| **img03: exact 'GATE42' -> CONTAINS 'GATE42'** (the code string must appear in the output; prose around it allowed). img01/02/04/05 unchanged (already contains). The 5 image bytes stay frozen (the v0 md5s stand). Both arms grade identically (MLX arm gate3 + parity arm contains path = case-insensitive substring) | op ruling 12-08: the gate tests whether the model READS the code, not whether it answers in exactly six characters - nemotron's sentence-form correct answer ("The code written in the image is **GATE42**.") proves exact-form was wrong; qwen35's misread (CATE4K4) still fails contains, so the misread is not laundered. The row + image stay frozen (one model read it correctly - the image is legible; qwen35's char-level misread is recorded data with its trace) |

## rerun9 findings (12-08; run record per cloudy ruling)

| finding | evidence |
|---|---|
| **(b) stage discriminator TERMINAL (kv-disc-b on the (a3) tree 2bf2c26+): the first layer where batched-prefill vs stepwise-decode K/V drift crosses the 1e-6 / 1e-4 boundary = layer 1 on BOTH phi4-mini and llama32-3b (STAGE-SUMMARY first-1e-6-layer=1 first-1e-4-layer=1, both logs) - same stage on both = ONE mechanism (cloudy sharpening). Pure-projection (identical-input, position 0) K/V drift is 4.6e-07 (K) / 1.7e-06 (V) at layer 0, jumps to 1.7e-4 (K) / 5.7e-4 (V) at layer 1 (phi4: 363-703 of 1024 elements differ) - a ~100x amplification that lands at the layer-1 QKV projection, the first block consuming laynorm'd residual. KV-cache update (a copy) and rope (norm-preserving) cannot produce that amplification; the dequant mapping / GEMM path is the leading suspect (the parked campaign's suspect)** | /home/andryo/kvdisc-b-phi4.log + /home/andryo/kvdisc-b-llama32.log (12-08 03:29-03:49Z); probe /tmp/kv-disc-b.py: batched prompt-cache prefill vs 978-step token loop, per-layer K/V capture at SDPA input, same 978-token battery prompt |
| **Defect-class confirmations, models 2-3: gemma-4-e4b id128 single-token loop at position 850 (token id 106) and nemotron-e4b id128 single-token loop at position 673 (token id 106) - both land in BOTH rerun9 passes at the same position (pass2 streams MISMATCH vs pin, idfull ok / match); same defect class as the phi4-mini red (degenerate loop output). The defect follows the compute path, not the model (cloudy ruling 12-08) - three models, two of them looping the same token id in the id128 regime** | rerun9 pass1 02:33:46Z + pass2 03:15:36Z gemma-4 slice lines; nemotron gap-pass1 04:07:38Z + gap-pass2 04:17:15Z slice lines (reports/rerun9-pass{1,2}-20261208-0201/ + reports/rerun9-nemotron-pass{1,2}-0358/slices.jsonl) |
| **qwen35-4b s09 honest-break record: graded FAIL under v1.1.2 in pass1+pass2 (9/10) - new model, new format (the delimiter-less "Thinking Process:" third form), rule registered AFTER its first grading pass; the rerun9 record stands graded-FAIL, re-grade under v1.1.3 rides the next full run after the (b) fix (the v1.1.3 entry above carries the pre-registration + the parity-arm same-form order)** | rerun9 pass1+pass2 qwen35-4b slice lines |
| **v1.1.3 rule VERIFIED on the real output (s09 full regen, greedy 1024 cap, 04:39 box time): 492 chars / 8 non-empty lines - "Thinking Process:" prose (5 numbered steps) + a dangling `</think>` closer (no opening span) + final line "OK". v1.1.3 extraction (last non-empty line) = "OK" = PASS; v1.1.2 first line = "Thinking Process: 1. **Analyze..." = FAIL as recorded. The dangling-closer shape is why last-line (not span-strip) is the right form for this model. Regeneration path: the gate3 text call exactly (encode chat + mlx_lm.generate max_tokens=1024); the first standalone attempt crashed on a kwarg typo in the throwaway script (temp= vs temperature) - harness unaffected** | box /tmp/s09-qwen35-full2.py output (04:39Z); gap-queue-0358.log [1/4] |
| **qwen35-4b s09 PARITY re-adjudication (llama arm, CPU): the first-run FAIL (parity-rerun9-0440) is an ARM CONFIG ARTIFACT, not a model/backend verdict - the thinking lookup compared the gauntlet repo slug against the downloaded local gguf path (always False -&gt; thinking fell back to "none" -&gt; the full stream graded against "ok"). Full s09 output captured (llama-cli b1-f10ff3b, Qwen3.5-4B Q4_K_M): well-formed raw form, [Start thinking] ... [End thinking], "OK" after the closer; under the pre-registered v1.1.2 raw branch WITH the correct thinking="free" the graded segment = "ok" = PASS. Arm fixes in this commit + the mmproj import fix (6c3b44d): both repos carry mmproj (unsloth Qwen3.5: mmproj-BF16/F16/F32; nvidia Nemotron: mmproj-BF16) - the image-parity re-run now actually runs the image gate** | box /home/andryo/s09-llama-full.log (full output); grading test: answer_segment(gen, "none")=FAIL vs (gen, "free")=PASS |
| **FIRST image-parity run (llama arm + mmproj-BF16, vision-capable build b1-f10ff3b) + nemotron s09 parity: qwen35 img01/02/04/05 PASS (counting + color), img03 = REAL vision misread - the model reads the GATE42 image as "CATE4K4" (char-by-char trace in output: C-A-T-E-4-K-4; G-&gt;C, 2-&gt;K, 7 chars for 6). nemotron-e4b: s09 = "OK" PASS; img01/02/04/05 PASS; img03 = CORRECT READ ("the visible text in the image is GATE42", final answer sentence) but exact-grade FAIL - the answer is a bolded sentence ("The code written in the image is **GATE42**."), full-text equality cannot match. Arm asymmetry recorded: the parity arm grades image rows on the RAW full text (no answer_segment - unlike the MLX arm gate3), so thinking-model exact rows are double-contaminated (thinking block + free-form sentence); exact-row design + arm symmetry = OP RULING TARGET (pre-registration discipline: rule change rides a new version, not a re-grade)** | box reports: /home/andryo/parity-rerun9-{qwen35,nemotron}-0446/report-llama.md; full outputs /home/andryo/img03-llama-full.log + /home/andryo/img03-nemo-full.log |
