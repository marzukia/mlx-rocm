# S5-2 run 7, step 4 — the gate-3 A/B (matched-clock, order-swappable, flock-held, box clean pre/inter/post)

Task 4 of RUN 7: the fix arm (venv-r7, lib `bfbb8b01…`, env unset = the default-on release path + the leak fix) vs the control arm (venv-ar SoT `cdb74a5794…` + `MLX_ROCM_RELEASE_SHADOW=1`, the standing release arm — both arms run the release path; the diff between the arms = the leak fix). M64 + M128, the 100-step warmup (the harness `WARMUP=100`, p50 over the warmup-excluded steps, exactly the standing gate face), no SDK preload (the md5 gates exclude SDK legs; the clean path), the 15 s clock cadence. One flock holder for the whole session; the box verified clean pre / inter-leg / post (kfd free at every check, no orphans, VRAM back to the 59.9 MB class at the end).

## The box-state window (on the record, both arms)

The release-ON legs all completed the full token count + the bit-identical md5 and then hit the **known artifact-tail segfault (rc=139)** in the post-decode artifact tail — the standing window (on both builds, every release-ON leg since ~20:19Z; the piboy box-state lane is chasing the window variable). Per the pre-crash-read protocol (4+ legs on record), every leg that completed the tokens + the md5 before the tail is a valid measurement leg; the rc class stays on the record. Because the window preempts the interpreter exit (and with it both the atexit handler and the runtime's pool check), the leak count face could not be read at the natural exit — so the leak gate was measured on a **clean-exit leak leg** (a harness variant byte-identical through the MD5 line, then a clean interpreter exit before the artifact tail; 16-token class — the leak is depth-independent: 1384 reproduced at 16/64/128).

## The legs (session 2026-11-28 23:13Z – 2026-11-29 00:01Z)

| leg | arm (lib / env) | maxtok | ms/step p50 (warmup-excl) | md5 (first100 / full) | exit | rc |
|---|---|---|---|---|---|---|
| SMOKE-AR7 | control (`cdb74a57…`, env=1) | 16 | 1575.713 | `3848086972…` / `3848086972…` | artifact tail | 139 |
| SMOKE-R7 | fix (`bfbb8b01…`, env unset) | 16 | 1579.030 | `3848086972…` / `3848086972…` (bit-identical) | artifact tail | 139 |
| CTRL-M64 | control | 64 | 1583.664 | `387b252b…` / `387b252b…` (record match) | artifact tail | 139 |
| FIX-M64 | fix | 64 | 1577.799 | `387b252b…` / `387b252b…` (**bit-identical**) | artifact tail | 139 |
| CTRL-M128 | control | 128 | 1580.840 | `6b3a4162…` / `23558e8f…` (record match) | artifact tail | 139 |
| FIX-M128 | fix | 128 | 1580.072 | `6b3a4162…` / `23558e8f…` (**bit-identical**) | artifact tail | 139 |
| LEAKAR-16 | control (clean-exit variant) | 16 | — | `3848086972…` / `3848086972…` | **clean** | 0 |
| LEAKFIX-16 | fix (clean-exit variant) | 16 | — | `3848086972…` / `3848086972…` | **clean** | 0 |

## The gate verdicts

1. **LEAK GONE: PASS.** The fix arm's clean exit (LEAKFIX-16, rc=0) prints **no `SharedSignalPool` warning — 0 signals leaked** — with the fix's own marker `[leakfix] exit: destroyed 16 tracked run-515 no-destroy streams`: the atexit handler ran, the batched destroy executed, and the runtime's exit check then found an empty pool. The control arm's clean exit (LEAKAR-16, rc=0) prints `Warning: Resource leak detected by SharedSignalPool, 1384 Signals leaked.` — **the exact record count, reproduced on this vehicle**. Mechanism confirmation: the 16 tracked per-chunk/in-capture streams held the entire 1384-signal count (each stream holds the runtime's signal set), so the run-515 no-destroy streams are the whole leak, and releasing them at interpreter exit (before the runtime's pool check — the atexit ordering assumption holds) retires the pool.
2. **NO TOKEN IMPACT: PASS.** md5 bit-identical at all three depths, both arms, first100 + full: `3848086972…` (16), `387b252b248fb4bbdc449ab0344204bb` (M64, the record), `23558e8ff3bebe180903f8553af85494` (M128 full + `6b3a4162…` first100, the record). The parity gate (the 05:13Z op ruling) holds: the token path is untouched.
3. **DECODE METRIC: PASS.** The per-step ms/step face (the standing gate face): the fix arm's p50 = **1577.8 / 1580.1 / 1579.0 ms (M64 / M128 / 16)** — the 1582.7/1584.9 release-arm class of record, no regression vs the control arm (1583.7 / 1580.8 / 1575.7, the same class). The sync-wait lever was NOT re-measured (settled: 61x, banked).

## The clock face (15 s cadence)

`dcefclk 219 MHz (level-1, the ceiling)` + `busy ~98–100` on **every leg of both arms** (the matched-clock framing basis; the inter-leg clock checks bound the matched-clock claim). The SYSFS `pp_dpm_sclk`/`pp_dpm_mclk` face was **unavailable in this session** (the files return `Device or resource busy`, even at idle with kfd free — a box-state class, the same lane as the rc=139 window; the run-6 framing sclk ~3300 MHz level-1 / mclk 772 MHz level-2 is the standing reference). The in-run clock state is framed at the dcefclk + busy class.
