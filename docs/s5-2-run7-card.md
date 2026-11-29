# S5-2 run 7 — card: the 1384 SharedSignalPool exit-leak fix leg (GATE 3 landed; all three gates PASS)

**Verdict: the leak is GONE and the fix is lossless — 0 signals leaked at the fix arm's clean interpreter exit (the control arm's clean exit prints the exact record count, 1384), the md5 is bit-identical at 16/64/128 tokens on both arms (first100 + full), and the per-step ms/step face sits in the 1582.7/1584.9 release-arm class with no regression. The parity gate (the 05:13Z op ruling) holds: the token path and the measured decode metric are untouched.** The fix (the atexit batch-destroy registry in `allocator.cpp`, 3 hunks, ~96 lines, the run-515 policy preserved mid-run) retires the two run-515 no-destroy stream sites — the per-chunk `shadow_chunked_copy` stream and the in-capture `raw_ptr` private stream — before the runtime's exit check. New on the record: the artifact-tail rc=139 window now hits the **standing venv-ar release-ON arm as well (3/3 legs, both arms, every release-ON leg since ~20:19Z)** — the build-vs-box-state attribution resolves toward **box state** (the standing 11-27 build is no longer census-clean in this window; the run-5b finding's build-specific framing is superseded on the record).

## The gates, on the measured data (session 2026-11-28 23:13Z – 2026-11-29 00:01Z, one flock-held holder, box clean pre/inter/post)

| leg | lib/env | maxtok | ms/step p50 | md5 (first100 / full) | exit | rc |
|---|---|---|---|---|---|---|
| SMOKE-AR7 | venv-ar `cdb74a57…`, env=1 | 16 | 1575.7 | `3848086972…` / `3848086972…` | artifact tail | 139 |
| SMOKE-R7 | venv-r7 `bfbb8b01…`, env unset | 16 | 1579.0 | `3848086972…` / `3848086972…` (**bit-identical**) | artifact tail | 139 |
| CTRL-M64 | venv-ar, env=1 | 64 | 1583.7 | `387b252b…` / `387b252b…` (record match) | artifact tail | 139 |
| FIX-M64 | venv-r7, env unset | 64 | 1577.8 | `387b252b…` / `387b252b…` (**bit-identical**) | artifact tail | 139 |
| CTRL-M128 | venv-ar, env=1 | 128 | 1580.8 | `6b3a4162…` / `23558e8f…` (record match) | artifact tail | 139 |
| FIX-M128 | venv-r7, env unset | 128 | 1580.1 | `6b3a4162…` / `23558e8f…` (**bit-identical**) | artifact tail | 139 |
| LEAKAR-16 | venv-ar, env=1 (clean-exit variant) | 16 | — | `3848086972…` / `3848086972…` | **clean** | 0 |
| LEAKFIX-16 | venv-r7, env unset (clean-exit variant) | 16 | — | `3848086972…` / `3848086972…` (**bit-identical**) | **clean** | 0 |

1. **LEAK GONE: PASS** — the fix arm's clean exit: no `SharedSignalPool` warning (0 signals), with the fix's own marker `[leakfix] exit: destroyed 16 tracked run-515 no-destroy streams`; the control arm's clean exit: `1384 Signals leaked` (the exact record count). Mechanism confirmation: the 16 tracked per-chunk/in-capture streams held the entire 1384-signal count, so the run-515 no-destroy streams ARE the whole leak, and the atexit ordering assumption (the handler runs before the runtime's pool check) holds on this vehicle.
2. **NO TOKEN IMPACT: PASS** — md5 bit-identical at all three depths, both arms, first100 + full: `3848086972…` / `387b252b248fb4bbdc449ab0344204bb` / `23558e8ff3bebe180903f8553af85494` (the records).
3. **DECODE METRIC: PASS** — the per-step ms/step face (the standing gate face): the fix arm's p50 = 1577.8 / 1580.1 / 1579.0 ms (M64 / M128 / 16) — the 1582.7/1584.9 release-arm class of record, in class with the control arm (1583.7 / 1580.8 / 1575.7). The sync-wait lever was NOT re-measured (settled: 61×, banked with run-5b).

## The clean-exit leak legs (why they exist)

The box-state artifact-tail window (rc=139, every release-ON leg of both arms, since ~20:19Z) preempts the interpreter exit — and with it both the atexit handler and the runtime's pool check — so the natural exit of the M64/M128 legs never reaches the leak count. The leak gate was therefore measured on a clean-exit harness variant (byte-identical through the MD5 line, then a clean interpreter exit before the artifact tail; the 16-token class — the leak is depth-independent: 1384 reproduced at 16/64/128). The 16/64/128 A/B legs stand as the token + metric + md5 evidence (pre-crash-read protocol: every leg completed the tokens + the md5 before the tail — valid measurement legs, the rc class on the record).

## The box-state finding (attribution update, on the record)

Run-5b's artifact-tail crash was build-attributed (the fresh fix build crashed 3/3; the standing venv-ar census arm completed clean at 298.4 s). In this run, the **standing venv-ar release-ON arm crashes identically** (SMOKE-AR7, CTRL-M64, CTRL-M128 — all complete the tokens + md5, then rc=139 in the post-decode artifact tail), every release-ON leg since ~20:19Z, both builds. The attribution resolves toward **box state** (the piboy box-state lane is chasing the window variable); the run-5b finding's build-specific framing is superseded. Also on the record: the SYSFS `pp_dpm_sclk`/`pp_dpm_mclk` face was unavailable this session (`Device or resource busy`, even at idle with kfd free); the in-run clock state is framed at the `dcefclk 219 MHz (level-1, ceiling)` + `busy ~98–100` class on every leg of both arms (the matched-clock face).

## The gates passed (the card's closing line)

- **gate (a) LEAK GONE** — 0 signals at the fix arm's clean exit; the control's clean exit = 1384 (the record). **PASS.**
- **gate (b) NO TOKEN IMPACT** — md5 bit-identical 16/64/128, both arms, first100 + full. **PASS.**
- **gate (c) DECODE METRIC** — p50 1577.8/1580.1/1579.0 ms, the 1582.7/1584.9 class, no regression. **PASS.**
- **parity gate (the 05:13Z op ruling)** — the token path is untouched (bit-identical), the measured decode metric is not regressed (in class). **PASS.**

## Residues (banked, not gate-blocking)

- The **artifact-tail rc=139 box-state window** (now both-arm, both-build; the piboy box-state lane owns it) — the default-on release path on this box in this window cannot complete the artifact tail; the pre-crash-read protocol bounds the damage (tokens + md5 + metrics are complete before the tail).
- The **sclk/mclk SYSFS face EBUSY** (even at idle) — the piboy box-state lane owns it with the window; the dcefclk + busy framing is on the record.
- The **build-vs-state attribution is resolved toward box state** (supersedes the run-5b build-specific framing on the record).

## The checks (the gate's closing lines)

- persona grep (the 9-class persona pattern set, the standing check of record) over the 5 new docs: **0 hits**.
- the wrap detector over the 5 new docs: **0 hits**.
- `uv run ruff check .`: **PASS** (the new files are docs + a patch artifact; the patch is a data file, lint-exempt class).
- size gate (`scripts/size_ratchet.py --base HEAD`): **PASS** (no source file touched; allocator.cpp is on the box, not in this repo).
- the 4 remotes (origin + the bare mirror + the gh mirror + the fork1 mirror) verified at the final head after push.
