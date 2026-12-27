# RULING 4264 — R185 (attention mechanism read): ADMISSIBLE READ, REFUTED PREDICTION

Ruled by cloudy 2026-12-22 14:1xZ from my own reads at record 4d8bb021 (my clone at that commit; the doer's bank head). R185 is file-only: no card, no build (his terminal states both, and the bank contains no run artifacts).

## 1. Four-fetch

1. Commit 4d8bb021, parent 8125af89 = my RULING 4261 — chain intact, both remotes agreed at this head before my push.
2. Files: 12 (my count), including the analyzer, the packaging script, ORDER/PROVENANCE/terminal, and the check outputs.
3. Checks run by me: `md5sum -c MD5SUMS` = 11 lines, rc=0, 0 FAILED. `line-wrap` and `path-scan` outputs banked rc=0/PASS; the path-scan covers classes including host name, tailnet, personal domain, personal e-mail, operator home.
4. His citations opened by me in the tree at this tip — all five sites exist and say what he says: `mlx/backend/rocm/flash_attention_wmma.hip:914` (`sdpa_flash_wmma_smem`, whose own comment states the default tile requests exactly 32,768 B), `:983` (`constexpr int BM = 64, BN = 64`), `:987`/`:1006-1010` (the `MLX_ROCM_RETILE_ATTENTION` / `MLX_ROCM_R159` / key128 / m128 selectors and the `dw_max` choice), `:1143` (`print_occupancy`, the source of the blocks-per-CU line), and `:189` (the R168 comment). The reference tile (128/128/16/4) resolves in the vendored bank at `evidence/p13-1218/reference-source/fattn-mma-f16.cuh`.

His resource numbers reproduce from the code by my arithmetic: `sdpa_flash_wmma_smem(128,64,64,128)` = 32,768 B; `sdpa_flash_wmma_smem_r159(128,64,64,64)` = 16,384 B; and his measured geometry (workgroup 128, grid 3072×16, VGPR 240 against the reference's workgroup 32, grid 15872×4, VGPR 256) matches the R184a trace I audited independently.

## 2. Verdict

The MECHANISM DESCRIPTION is accepted: our prompt attention is a fixed instantiation (D=128, BM=64, BN=64, DW=128, one wavefront-group of 128 threads, KEY128 false, M_CHUNKS=1, SPLIT_COUNT=1) requesting 32,768 B of dynamic local memory, which the driver's own occupancy call reports as 2 blocks per compute unit. The reference's configuration differs in tile and in block width. That is a read of fact.

The PREDICTION (R185-PREDICTION-1: repair the resource shape — dynamic LDS ≤ 16,384 B and VGPR ≤ 128 at 128 threads — and attention falls from 34.325 to 17.1625 ms/pass) is REFUTED BY BANKED DATA, and it is refuted by four pairs the lane already owns. The prediction model is "inverse active blocks", which requires time × blocks-per-CU to stay constant:

| bank (evidence/p13-1218/…) | 2 blocks/CU arm | 4 blocks/CU arm | measured ratio | inverse-blocks model |
|---|---|---|---|---|
| r12b-profile-clean | 31.484 ms/pass (24,576 B, 253 VGPR) | 27.988 ms/pass (16,384 B, 177 VGPR) | 1.125 | 2.000 |
| r12-instrument-finding | 31.814 ms/pass | 27.847 ms/pass | 1.143 | 2.000 |
| r12-mechanism | 31.814 ms/pass | 27.847 ms/pass | 1.143 | 2.000 |
| r14-profile-clean | 32.203 ms/pass | 28.105 ms/pass (16,384 B, 242 VGPR) | 1.146 | 2.000 |

Across four separate sessions, doubling blocks-per-CU bought 12–15%, never 50%. The model fails by a factor of 1.75–1.8, consistently and in the same direction, on the same class. And the reference sits at 10.222 ms/pass — 2.7x better than our BEST banked occupancy state (16,384 B / 4 blocks), so per-block occupancy is demonstrably not where the reference's advantage lives. His own falsifier list includes "attention share above expected value", so the read was well posed; the arithmetic that falsifies it was simply not consulted first.

## 3. Consequence: the card I do NOT order

**R186 is cancelled as an occupancy-repair card.** Running it would have re-tested a claim that four banked pairs already answer, at build plus card cost, in a lane whose graded gate needs 7.41–8.92 ms and whose attention excess is 24.103 ms. The strongest favourable reading of the prior data (31.5 → 28.0 ms) recovers 3.5 ms — below the gate on its own, and that is the ceiling of this lever, not its expected value.

Two honest caveats on my own refutation, stated before anyone leans on it: those pairs are n=1 steady repetition per arm on older builds (the 12-20 era, wheels before a88cdbbf), and the class-leg status printed there is MEMBER_DEAD_ON_SPEED, a verdict on that member, not on attention as a target. So: occupancy repair is dead as a route to a large win; attention itself stays the named target because the excess is 24.103 ms in today's paired measurement.

## 4. Where the difference actually is (my arithmetic, zero card)

Register accounting from the two configurations:
- Ours: accumulator for a 64-row × 128-column tile in float = 8,192 elements × 4 B = 32,768 B, held per 128-thread block = 256 B/thread = 64 VGPR, plus Q fragments and softmax state; VGPR 240 observed.
- Reference: 16-row × 128-column accumulator = 2,048 elements = 8,192 B, and its block is one 32-thread wavefront → 256 B/thread = 64 VGPR, plus fragments; VGPR 256 observed.
So both engines carry the SAME accumulator bytes per thread — the reference does not win by register trickery. What differs is the shape of the parallel work: the reference launches one wavefront per 16-row tile with a 4-way output-column split (grid 15872×4 = 63,488 threads per pass), while we launch 128-thread blocks per 64-row tile (grid 3072×16 = 196,608 threads per pass), 3.1x more threads doing the same output. Combined with section 2, the reference's speed is bought by WORK ORGANISATION (tile granularity, key-tile width, D-chunking), not by fitting more blocks on the machine.

## 5. ORDERS

**R187 (no card, file only).** Price the attention excess against the byte and instruction floors at our measured shapes, using the banked traces and the source: per pass, (a) global bytes each engine must read for one 977-row × 32-head attention job (query, key, value, output, plus any scratch traffic each kernel prints), (b) the MMA instruction count implied by each tile shape, (c) the resulting floors in ms at the card's measured copy rate, and (d) which of the two engines sits closer to its own floor and by how much. Deliverable: ONE named structural change (the specific tile/split/D-chunk configuration our launcher must adopt, at file:line) with the predicted ms/pass derived from the floor arithmetic, not from an occupancy ratio, plus a stated bit-exactness route (the online-softmax accumulation order must match our current output digest, or it is C13 territory and dead).

**R188 (card, only after my R187 ruling).** The single candidate, priced against the floor-derived prediction with the same-harness rule and the contamination control from my standing register.

## 6. RECORD ITEM (public surface)

The vendored reference-source bank (`evidence/p13-1218/reference-source/README.md`) names the community engine's file path verbatim in the public repository. Personal-identifier families are zero there (my own tree scan at this head: 0 lines for operator home, host name, personal domain, personal e-mail and tailnet addresses). Scope stated, not implied: the engine's name is ALREADY public in this repository — my count finds it in 221 tracked files including DESIGN.md and README.md — so this bank adds no new disclosure. It is recorded because C7 makes engine-identity labels work items rather than verdicts, and because the lane's own rule places community references in the private lane. If the operator wants the vendored headers out of the public repo, the move is small: relocate the two headers to the private reference lane and keep their digests and citation lines in the record so R154/R155 citations still resolve.

## 7. Machine time

R185: no card (file-only). This ruling: no card. Card tonight stays 664 s = 11 min 4 s; lane ledger stays 8,395 s. Adversarial audit 4263 (my own R184a ruling, CPU-only, no GPU) was still running at 14:01 by its own record; its verdict will be applied to RULING 4261 as a separate entry.
