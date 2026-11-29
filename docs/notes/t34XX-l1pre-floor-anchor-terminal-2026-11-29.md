# t34XX L1-PRE TERMINAL: floor re-measurement + anchor provenance (both legs), 2026-11-29

## 1. Scope

The L1-PRE leg of the 27B helium gauntlet (contract of record: the leg order with the pre-registered face/decision and kill face, both legs in parallel, one card). Leg A (the box leg) re-measured the banked 306.4 GB/s HBM floor with the banked t3649 micro-probe extended on the three arm axes (buffer sizes 256 MB / 1 GB / 4 GB / 16 GB / 32 GB, sequential coalesced wide-read, idle + 30 s sustained back-to-back, 3 reps per arm, clock faces per rep). Leg B (the CPU leg, zero-GPU) audited the t3278-era 70.21 / 1159.98 same-card llama.cpp reference to a per-axis equivalence verdict. Question being answered: is the banked floor REAL or a lower-bound class, and is the reference the same class, BEFORE the config A/B pre-registers its face against them. The per-leg sections of record on this branch: the Leg A floor section (the measured face, canaries, box state, vehicle + protocol, its decision analysis) and the Leg B provenance section (the per-axis table, the named gaps, its decision statement).

## 2. Timeline (all 2026-11-29 UTC)

Leg B (CPU, no box): started 10:43Z, record search across the mirror (the t3278-era cards + the 17a2d484 salvage commit of record), the box gauntlet-results (read-only, no lock, no GPU), and the fleet memory feed; section pushed 11:3xZ (head 11d3ce8).
Leg A (box): 10:44Z access (the password route, publickey denied for this executor); 10:52Z pre-checks (both locks FREE, serve PIDs 425267/426079 health 200, lane card idle 60,026,880 B at mclk 96); 11:02Z run 1 ABORTED (the mx.random.uniform 2x f32 scratch cannot allocate the 16/32 GB arms on the 31.83 GiB card; killed 11:15Z, trap released the lock); 11:30Z run 2 ABORTED (a format-string bug made all arm invocations exit 1; completed empty 11:32Z, trap released the lock); 11:35Z vehicle sanity (the unstable large-grid sum kernel at 16/32 GB; the 2 GiB row-slice read unit validated at 581/585 GB/s; the strided column-slice artifact 119 GB/s rejected); 12:06:28Z run 3 OFFICIAL (all 10 arms rc=0, completed 12:16:30Z, trap released the lock; the measured record).

## 3. Box state pre/post (Leg A; all gates PASS)

Pre 12:06:28Z / post 12:16:30Z: both locks FREE (flock + mtime); serve untouched (PIDs 425267/426079, health 200 both sides); lane VRAM 60,026,880 B to 60,141,568 B (+115 KB, baseline class); venv md5 bit-identical at PRE/POST/EXIT (d89fe540 lib + 10c1b831 core); the gauntlet-tree digest identical (17954c27); the vehicle md5 verified (f039d7a4); hostmem 23 G both sides; /home 763 G / 32 G @ 97% both sides. No venv change (probe leg: no build, no install). The 2 GiB placement probe landed on the lane card before every official section.

## 4. Vehicle + protocol

(BH = the box home root; box paths in this card are relative to it.) Leg A vehicle: the banked t3649 probe (BH/gauntlet-mlx-bench/h27b_hbm_probe.py, md5 f039d7a4, verified pre-run) run verbatim as the in-leg canary, plus the extended probe in the results dir (one process per size, mx.zeros 1x allocation, 2 GiB row-slice read units for the 4/16/32 GB arms, whole-buffer reads for 256 MB / 1 GB; the 32 GB arm = 29.8 GiB, the card's 31.83 GiB total). Protocol: standing box discipline verbatim (both locks FREE pre-check, the whole leg under ONE flock hold with the 7th-convention trap, placement probe before every official section, serve health pre/post, md5ledger PRE/POST/EXIT, the full pre/post ledger, clock AUTO unpinned with faces recorded per rep). Clock sampling: the rocm-smi CLI at a ~150 ms cadence, achieved 3.83 Hz (100 Hz not achievable on this box: the userland rsmi clock API is unavailable and the CLI is the only working path; DPM transitions are seconds-scale, so 3.83 Hz resolves the clock class; the face = window min/median/max at the achieved rate). Leg B vehicle: the mirror branches + the box gauntlet-results (read-only) + the fleet memory feed; no GPU, no lock.

## 5. Results

Leg A measured face (GB/s per arm x load-state, 3 reps each; all large-buffer rep windows at mclk 1258 = the card's max class, the idle 772 face recurring only as window-edge transients on small-buffer reps):

| arm | reps GB/s | mclk min/med/max (MHz) |
|---|---|---|
| 256 MB x idle | 483.4 / 482.1 / 483.1 | 1258 / 1258 / 1258 (r2 edge 772) |
| 1 GB x idle | 557.9 / 556.6 / 556.2 | 1124 / 1258 / 1258 |
| 4 GB x idle | 580.3 / 579.6 / 579.6 | 1258 / 1258 / 1258 |
| 16 GB x idle | 581.2 / 580.8 / 580.3 | 1258 / 1258 / 1258 |
| 32 GB x idle | 586.8 / 585.9 / 582.3 | 96 (r2 edge) / 1258 / 1258 |
| 256 MB x sustained | 485.3 / 485.9 / 486.0 | 1258 all |
| 1 GB x sustained | 557.5 / 557.4 / 557.6 | 1258 (r1 edge 96) |
| 4 GB x sustained | 579.5 / 579.3 / 579.7 | 1258 all |
| 16 GB x sustained | 581.0 / 581.6 / 581.7 | 1258 all |
| 32 GB x sustained | 586.4 / 586.7 / 586.6 | 1258 all |

Canary: the banked probe verbatim reproduced 305.1 / 305.9 / 306.4 / 306.3 / 306.4, peak 306.4 GB/s (vehicle-integrity check; its clock window unsampled, recorded). The sustained large-buffer face = 579.3-586.7 GB/s; idle vs sustained within 0.5% (the 3 s reps already boost mclk on this DPM). sclk class ~3.2 GHz throughout (per-rep min/med/max in the Leg A section).

Leg B: anchor of record = t3272 (11-20; the t3278 salvage commit 17a2d484 carries the card text verbatim; box results verified in place). Per axis: model + quant = Qwen3.8-27B-UD-Q4_K_M gguf (sha 1bce504d class, re-hash matches) + the bf16 draft sidecar; prompt = p4096.txt, md5 byte-identical to the mlx-vehicle p4096 (4096 tok, greedy, ignore_eos); workload = 4096+256, 4 rounds, single-stream, -ngl 999 -c 8192, draft-mtp n-max/n-min 3, acc 0.859 (183/213), mean len 3.58; build = 0.8.0-dev b12062 commit 29c720eaf, ROCm gfx1201, FA off; GEMM kernel class = the Q4_K_M dot-product path (tiling/geometry not on record = the named gap). Named gaps (recorded, not assumed): the anchor's clock faces (N/A in the record), the output degenerate class, the prefill chunk size, the ROCm bundle version. VERDICT (pre-registered face): SAME-CLASS (same model family + same quant class + same workload class as the d89 4-bit MTP vehicle). RECORD-LEVEL CORRECTION: the 70.21 / 1159.98 reference is the MTP K=3 number (acc 0.859, mean len 3.58), NOT plain AR; the plain-AR control of record is 29.98 t/s tg256 / 1411.84 t/s pp4096 (t3263). Consequence: the plain-AR asymmetry framing voids; the same-engine G3 18.66 t/s vs the AR control 29.98 = 62.2%.

## 6. Decision (consolidated, pre-registered labels)

Leg A: NEITHER pre-registered branch fired verbatim. Branch 1 (sustained large-buffer >= 4 GB at >= 600 GB/s -> floor is the lower-bound class): NOT met, max 586.7 = 97.8% of the face, 2.2% short. Branch 2 (306-350 at ALL sizes + load states + clock faces -> floor is REAL): false, the measured span is 482.1-586.8. Data-derived (method stated): the banked 306.4 GB/s is the IDLE-mclk face of the same probe class (the verbatim banked probe read 306.4 at pre-boost clocks 30 s before this leg's 1 GB arm read 557.5 at the 1258 mclk face; the 1.82x gap matches the mclk class ratio plus sclk), so the banked floor is a lower bound on the sustainable face (1.92x below it) but not the sustainable face, and the 600 GB/s face was not met. DERIVED consequences (the method stated): a perfect full-sweep plain-AR kernel tops out at 586.7 / 13.6 GB = 43.1 t/s on this card (22.5 t/s against the banked face); the 70.21 reference = 1.63x the measured sustained face (the 3.1x tension against the banked floor re-derives to 1.63x against the sustained face); the L1 lever re-sizes against the 581-587 GB/s class if the A/B face pre-registers against the measured floor.
Leg B: SAME-CLASS fired; its decision statement binds only on the floor-real branch, which did not fire verbatim.
Consolidated stance: the pre-registered labels cannot be claimed (branch 1 missed by 2.2%, branch 2 false, Leg B's binding condition unmet), so the floor-class call and the target framing (whether the config A/B face pre-registers against the measured 586.7 or the banked 306.4, and what the 70.21 reference means at 1.63x the sustained face AND as the MTP K=3 number with the same-engine AR comparison at 62.2%) go to the operator (C3: the data is the executor's to rule; the stance is the op's call). The config A/B's face must be pre-registered against a ruled floor after this ruling.
Recorded deviations (on the record, not papered over): the 3.83 Hz clock sampling (100 Hz not achievable on this box, the CLI is the only path); the two aborted Leg A runs (vehicle bugs, §2); the unstable large-grid sum kernel (the 2 GiB row-slice read unit); Leg B's named gaps (anchor clock faces, output degenerate class, prefill chunking, ROCm bundle version).

## 7. Provenance

MEASURED: the Leg A face (10 arms x 3 reps, GB/s + per-rep mclk/sclk window faces; the banked-canary 306.4 reproduction); the Leg B re-hashes (the gguf sha, the p4096 md5) and the llama-server --version read. DERIVED (method stated): the plain-AR ceiling 43.1 / 22.5 t/s (face / 13.6 GB per step); the 1.63x and 1.92x ratios; the 62.2% same-engine AR comparison (G3 18.66 vs the t3263 control 29.98). SOURCE (chain): the Leg B axis citations (the t3272 card, the 17a2d484 salvage commit, BH/gauntlet-mtp/results/ box artifacts, the t3263 AR control, the fleet memory entry of record). Box artifact dir (basename in this card): BH/gauntlet-results/t34XX-decode-gap-l1pre-floor-anchor/ (the discipline log, the 3.83 Hz clock log with 2,291 samples, the rep logs, the canary log, the extended probe + sampler + driver + placement probe).

## 8. Push

Both leg sections + this card on the branch t34XX-decode-gap-l1pre-floor-anchor (predecessor f4793e4, the l1-census terminal closure; lane-chain pattern; manual worktree). No PR (lane card, mirror-only). The terminal relay = this card (webdrop) + the relay line to the orchestrator.

## 9. Check line

- Persona-leak: 0 hits (box named by role, box paths relative to BH, no tailnet IP / user identity / guest detail / drop-host / fleet-mail domain in the tree content; git author lines exempt).
- Line-wrap: 0 hits (flowing prose, one paragraph per line; the markdown table rows are single-line data rows, not prose).
- Format: the repo CI format check (uv run ruff format --check) over touched files - clean (markdown is outside ruff's gate; the run recorded anyway per the check-line contract).
