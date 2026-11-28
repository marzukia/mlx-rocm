# S5-2 run 5, step 2 — the mechanism census of record (stock vs shadow M64) and the 58× attribution

The mechanism census measured the run-4 58× (per-call wait 952 µs stock vs 16.4 µs shadow on the 1 043 in-step device syncs) at the per-call level with the extended interposer (the per-stream state at every `hipDeviceSynchronize`). Vehicle: `venv-ar` (`cdb74a5794…`) both arms, plain c7run-r4, NO SDK (the run-3 finding: the SDK changes the token stream on this wheel), no build (the census is on the standing control wheel). Data: banked at `/home/jimmy/s52r5-data` (the per-call host logs, 16 MB).

## The legs

| leg | env | md5 | wall class |
|---|---|---|---|
| MECH-STOCK-M64 (17:10Z–17:27Z) | stock, interposer | `387b252b…` (record match; 6 narrow-margin steps) | p50 2693.4 ms (record 2713.3 class); tps 0.3693; prefill 201.0 s; wall_exit 381.9 s |
| MECH-SHADOW-M64 (17:33Z–17:38Z, SURVIVED the kill — detached flock-held) | `MLX_ROCM_RELEASE_SHADOW=1`, interposer | `387b252b…` (BIT-IDENTICAL to stock — the shadow path is host-side only, re-confirmed at the census level; 6 narrow-margin steps) | MS-STEP p50 (warmup-excl) 1582.7 ms (the run-4 1579.1 / t3621 1584.4 class reproduced); leg span 298.4 s |

## The per-call census (attribution output, both legs)

| quantity | stock | shadow |
|---|---|---|
| `dqs` (device-sync state) lines | 84 784 | 84 784 |
| `hipMemcpyAsync` (whole leg) | 16 | 16 |
| `hipStreamSynchronize` | 16 | 16 |
| `hipHostMalloc` | 27 045 | 27 061 |
| devsync dur µs: p50 / p90 / max / total | 2064 / 5 030 992 / 45 244 147 / 219 597.9 ms | 1583 / 167 446 / 44 790 880 / 175 901.7 ms |
| slow (>100 µs) / fast | 84 784 / 0 | 84 784 / 0 |
| slow-sync pending state: default=0 pending=0 | 52 143 | 58 479 |
| slow-sync pending state: default=0 pending=1 | 32 640 | 26 304 |
| slow-sync pending state: default=1 pending=1 | 1 | 1 |
| slow syncs with an async copy <2 ms before | 0 / 84 784 | 0 / 84 784 |
| distinct async-copy stream ids seen before slow syncs | 0 | 0 |

## The 58× attribution

1. **The call structure is identical in both arms** — 84 784 device syncs, 16 async copies, 16 stream syncs, ~27 050 host mallocs. The lever removes no calls (the run-4 finding, now at per-call resolution): it changes the WAIT, not the work dispatched.
2. **The slow syncs wait on a SINGLE tracked stream** (census 5, the per-stream state lines: stream `0x3e54a6b0` — not the default stream, not one of the 16 async-copy streams; the stream is created outside the interposer's tracked set — a runtime-internal delivery stream). Stock: 32 640 slow syncs with that one stream pending; shadow: 26 304. Even the shadow arm has the pending stream on most slow syncs — so the 58× is NOT "shadow has no pending work"; it is the WAIT-SEMANTICS difference on the same pending structure.
3. **The whole-leg wait totals** (219.6 s stock vs 175.9 s shadow, Δ43.7 s) account for less than the whole wall gap (381.9 s vs 298.4 s, Δ83.5 s) — consistent with the run-4 decomposition (the non-sync share near-identical, +8.9%): the sync class is the named lever, the remainder (GPU-at-sub-200 MHz + launch) is the other half.
4. **The decode copies are BLOCKING** (`hipMemcpy`, D2D/D2H at 8 KB each — the host log tail class), never the 16 async copies: the per-op staging runs inline, and its completion is what the in-step device sync waits on. The T3434 release-on-completion + per-chunk KFD completion-event retirement (step 1) is the named existing-path mechanism by which `RELEASE_SHADOW=1` makes the same 1 043 in-step syncs return in ~16 µs (the work completes/retires on the delivery stream without the per-op completion dependency) while the stock path pays the full per-op wait (~952 µs).
5. **The open sub-mechanism at the kill** (17:32Z): whether the shadow env gates the SYNC ITSELF (the allocator's shadow semantics — the `ensure_host_shadow` read was in flight). The census establishes the fact class (same pending structure, different wait); the exact source line the fix must touch is the first item of RUN-5b.

## Wall-incident record (process finding, on the record)

The 4 h backstop was consumed by the in-session crash discovery (the WIP-tree decode-start crash + the bisection, ~2 h) + the tooling repairs (the interposer `dqs` format, the `hipStreamCreateWithPriority` interpose, the script indexing, the dlopen fallback). The leg design (read → build → A/B) did not anticipate the WIP-tree state. The binding corrections for the continuation (per the landing ruling): the box-state check at dispatch; the state-recovery commit (step 0); the WIP-SMOKE gate (a ~5 min decode-start smoke of the tree BEFORE investing in the A/B session) at the top of every future fix leg.
