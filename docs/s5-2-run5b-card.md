# S5-2 run 5b — card: the sync-wait fix leg (GATE 3 landed; the wall face not met; a NEW named finding)

**Verdict: the fix WORKS on the named lever and is lossless — the sync class drops 61× to the shadow face, the md5 is bit-identical at M64 AND M128, the decode metric is 1.72× — but the pre-registered wall face (≥1.5×) is NOT MET (1.31× total wall; the shadow face itself was 1.28× — the 1.5× face was never in the data, diluted by the shared prefill), and the fix build carries a NEW named finding: the post-decode artifact-tail segfault (rc=139, 3/3 legs) — the 27B residual class on the 9B vehicle.** Per the gate-4 landing: the named finding stands, the env-gated release path on the standing venv-ar is the mitigation of record, the default flip on a fresh build is not yet ship-able, and RUN-6 proceeds.

## The gates, on the measured data (session 20:13:30Z–20:44:55Z, one flock-held holder, control-first, box clean pre/inter/post)

| leg | lib/env | ms/step p50 | md5 | rc |
|---|---|---|---|---|
| CTRL-M64 | venv-ar `cdb74a5794…`, stock | 2726.5 (record class) | `387b252b…` (record match) | 0 |
| FIX-M64 | venv-r5b `461473a3…`, default on | 1584.9 (the 1582.7 shadow face reproduced) | `387b252b…` (**bit-identical**) | **139** |
| CTRL-M128 | venv-ar, stock | 6361.6 (degraded-clock class) | `23558e8f…` | 0 |
| FIX-M128 | venv-r5b, default on | 1583.7 (full step speed) | `23558e8f…` (**bit-identical**) | **139** |

1. **Sync class → shadow face: PASS** — the per-step device-sync wait total: CTRL 984 ms/step vs FIX **16.1 ms/step = 61×**, the 17.1 ms p50 shadow face reproduced within 6%.
2. **Wall ≥1.5×: NOT MET as written** — M64 total-wall ratio 383.8/292.4 = **1.31×** (the census shadow face 1.28× — the gate's 1.5× face was never in the data; the total wall is diluted by the shared prefill). The decode-only ratio 175.1/101.6 = **1.72×** and the per-step ratio 2726.5/1584.9 = **1.72×** (the 1.5× class IS met on the decode metric). M128 per-step 6361.6/1583.7 = **4.02×** (the 3rd leg ran on the degraded-clock state; the clock sampler returned timestamps only — `rocm-smi --showclocks` produced no SCLK line in any sample, a tooling gap on the record).
3. **md5 bit-identical: PASS at M64 and M128** (both arms, first100 + full) — the token path is untouched by the default flip (no A2a near-tie check needed).
4. **THE NEW NAMED FINDING (gate-4 class): the release path in the venv-r5b build segfaults (rc=139) in the post-decode artifact tail in 3/3 legs** (the 16-token smoke, FIX-M64, FIX-M128 — all complete the full token count + the md5, then crash before DONE-STATS; no artifacts written). This is the 27B shadow residual class (P2 terminal: "shadow 1.71x faster but segfaulted rc=139 in the post-decode artifact tail") surfacing on the 9B vehicle — in THIS build. The census shadow (the venv-ar lib + env-gated, the same code path) completed the 64-token leg clean (298.4 s). The build-vs-box-state attribution is OPEN (the same source path, a different build: the 11-27 venv-ar build vs the 11-28 2.7-min fix build — or a box-state dependency); named residue for RUN-6.

## The 58×, corrected (per-call resolution, on the record)

The per-call census: both arms' in-step syncs sit in the **same 1–5 ms class** (p50 2.1 vs 2.9 ms; zero fast syncs in either arm). The 58× is a **per-STEP wait-total class** (984 → 16.1 ms, 61×), driven by (i) the per-step sync COUNT (1 029 vs 628 — the release path dispatches 39% fewer in-step device syncs) and (ii) the average per-call duration within the shared class (957 µs vs 25.6 µs — the stock distribution has a long heavy tail). The run-4 per-call 952 µs vs 16.4 µs figure was the per-step total divided by a fixed sync count — a **division artifact**. The named finding stands in its corrected form: the per-step sync-wait class is the lever; the per-call wait is a shared 1–5 ms class; the per-step count is 39% lower under release.

## Gate-4 landing (the named finding stands)

The fix (the release path, default-on — `g_release_shadow` flipped, the R5 probe hunks removed, allocator.cpp only, 3 hunks) **removes the per-step sync wait (61×) without breaking the token semantics (bit-identical at M64 and M128)** — but it carries the artifact-tail crash in this build. **The OP-stance mitigation gets its mechanism-backed presentation: the env-gated release path on the standing venv-ar lib (`MLX_ROCM_RELEASE_SHADOW=1`, the census-clean 9B vehicle record) is the mitigation of record; the default flip on a fresh build is not yet ship-able** (the artifact-tail crash + the open build-vs-state attribution). RUN-6 proceeds per the re-sequence.

## The mechanism (step 1, closed)

The sub-mechanism from the killed leg, answered from source: the env does **not** gate the sync — the `raw_ptr()` wait is an unconditional device-wide sync (the logging macro never skips it); `g_release_shadow` gates only the **shadow lifecycle** (the `hipFreeHost` after the H2D completion), which forces the KFD completion-event retirement on the runtime-internal delivery stream (the single tracked stream, pending on both arms) — stock: the pinned shadow stays allocated → the event is not promptly retired (the gfx1201 property) → ~952 µs waits; release: the free forces the retirement → ~16 µs. The fix = the T3434/T3435 release-on-completion path, default-on — the exact code path the census shadow arm ran (bit-identical md5, no crash).

## Process + residues

- Per-step commits EARLY (step 1 at 21147aa, step 2 at 7ae8450) — the t3629 zero-commit process finding stands corrected for this leg (2h49m wall, $0.94, no backstop burn).
- WIP-SMOKE gate held at the top (16-token decode-start smoke PASS before any investment) — the t3629 ~2h crash-discovery cost not repeated.
- B3 re-adjudicated: the B3 wheel IMPORTS OK in a clean venv (the 16:51Z import failure was venv-specific, not a wheel property); the B3 A/B verdict is still NOT RUN (tooling failure, rc2=127) — named residue.
- Box state of record: tree b9cb137 + WIP diff of record + the fix diff applied (allocator only); venv-r5b = the fix venv (lib `461473a3…`); venv-ar `cdb74a5794…` = the SoT, untouched. Clock sampler gap (`--showclocks` produced no SCLK line) = named tooling residue for the run-6 framing (the efficiency % framed at the measured in-run clock state).
