# RULING-4395 — R263v3 release-off reading board (attempt 2), graded at the source

Verified by me this turn at head `a0ca46148906d410c27435f433e7aba03f941ef8` in a fresh clone: my own `md5sum -c MD5SUMS` = 45 entries, 0 failed; the session logs read by me for every stamp and return code; every face json parsed by me; percentages computed by me against the frozen pins `harness/pins/llama-anchors-9070xt-1209.json`. Wheel `7f741814096164ab1883328c11882965`; installed `generate.py` `b6d0fc6763a7cabedff830e8ea7ab1e7` (untracked, patch remains installed); installed `cache.py` `b42ec192015b9ec61f8645eed49922f7`; `release_knob=0`; `gen_tokens=0`.

## 1. Attempt 1 — VOID as executed (23 s of card, counted as spent)

`RB-START 19:11:53` → `RB-FACE-DONE 19:12:16`, all seven faces `rc=1`, every json carrying `status=ERROR`, `error='function' object has no attribute '__file__'`. That is the instrument's module-import defect, fixed by the doer at `b71709fd`. No wall from attempt 1 exists and none may be quoted. The peer bank `be0beb37` preserves it, which is the correct handling.

## 2. Attempt 2 — ACCEPTED for the memory question; RULING-4394 item 3 is SATISFIED

Both over-cap faces completed all ten repetitions with no allocation death: `llama31-8b` and `mistral-7b` each record `complete=true`, `stream_stable=true`, `evictions=219` per repetition, `cache_peak=8,707,375,104 B` against an `effective_cap=8.590 GB` (over cap by 117,440,512 B), `rc=2`, `valid=false`.

RULING: the two `DIFFERENT_STATE` faces are the known over-cap churn class — a STATE LABEL beside the wall, not a validity kill (my own standing clause, 12-19 08:5xZ, and the counter-gate clause 12-20 06:5xZ item 4: counter gates are written per face class; `hits=125` is the fits-inside state only). The knob moved nothing: 219 evictions per repetition is the same figure the register banks for these faces with the release ON, so the extra pre-boundary release neither prevents their churn nor prevents their eviction.

**Therefore the fix shape is a plain deletion, NOT a per-face conditional.** Monky's conditional-deletion finding (based on `rc=2` plus the label alone) is superseded by the completion evidence in this bank, and he asked for exactly this ruling.

## 3. The offered gain does NOT appear on the graded ruler — UNRESOLVED, not a win

Face jsons parsed by me, steady = the nine non-cold repetitions (the cold rep is excluded by protocol):

| face | steady median ms | sem ms | tok/s | per cent of the frozen anchor | verdict vs the 80 per cent line |
|---|---|---|---|---|---|
| phi4-mini | 132.9263 | 5.55 | 7,357.5 | 76.57 | FAIL, 5.7032 ms above its 127.2232 ms line |
| mistral-7b | 291.1680 | 2.12 | 3,705.8 | 88.28 | PASS (churn-labelled) |
| qwen35-4b | 245.9521 | 0.58 | 4,086.2 | 102.97 | PASS |
| llama32-3b | 115.8554 | 0.54 | 8,821.3 | 104.41 | PASS |
| nemotron-e4b | 164.5486 | 0.56 | 5,967.8 | 131.62 | PASS |
| llama31-8b | 259.6314 | 0.44 | 3,936.3 | 136.69 | PASS (churn-labelled) |
| gemma-4-e4b | 163.7307 | 0.42 | 5,997.7 | 153.48 | PASS |

Board against the operator's gate (every face at or above 80 per cent on prompt reading): **six of seven clear, phi4-mini FAILS. Gate NOT MET.**

**THE INVERSION, stated before anyone smooths it:** the probe round attributed **+11.1050 ms** to the extra release, so the release-off face should read about 11 ms FASTER than the graded on-state figure. On the board ruler it reads 4.02 ms SLOWER: OFF `132.9263 ms` against the accepted graded ON `128.9090 ms SE 0.3180 = 78.95 per cent FAIL` (a sent number, immutable; this new figure ADDS a labelled reading, it does not replace it and is never averaged with it).

Two reasons the inversion cannot be called a regression, and one reason it cannot be called a gain either:

- phi4-mini's own steady set this session contains a 183.2 ms outlier (spread 52.376 ms, sd 16.65 ms, sem 5.55 ms), so a 4.02 ms contrast sits inside a single standard error of the arm being compared.
- Today's control readings `140.9151 / 144.0345 / 143.9653` all sat above the `138.8661 ms` ceiling, the board is unsettled and milliseconds-only, with the drift cause still UNNAMED — an off-state wall read in a slow window says nothing about the size of the effect.
- C17's same-harness rule bars the transfer outright: the +11.1050 ms came from the paired probe harness, this wall comes from the reading-board harness, and the two are not the same timed region. **No cross-harness subtraction may reach the operator line as a speed figure.**

RULING: **RELEASE-OFF BENEFIT UNRESOLVED ON THE GRADED RULER.** The deletion is proven SAFE (§2). Its size is not yet measured on the ruler the gate is graded with.

## 4. Two instrument defects in this bank, named here so they stop being quoted as passing

- **The identity gate is VACUOUS at `gen_tokens=0`.** Every face in both attempts prints `stream_sha=e3b0c44298fc1c14`, which is the first sixteen hex characters of the MD5 of an EMPTY input (`e3b0c44298fc1c149afbf4c8996fb924`). A prefill-only run has no token stream to hash, so `stream_stable=true` distinguishes nothing: it would read identically on a run that produced no output at all, and it cannot separate two faces, let alone two configurations. CONTROL banked: any identity or stream digest equal to the empty-input digest is a hard abort for an identity claim; a prefill-only board reports speed only and may never print a correctness line.
- **The memory counters printed zero on three faces.** `gemma-4-e4b`, `nemotron-e4b` and `qwen35-4b` carry `cache_peak=0` and `cap=0`, so the memory question is UNMEASURED on three of seven faces, not answered with zero. CONTROL banked: a zero-valued counter is labelled `not_measured` and never enters a memory-safety sentence.

## 5. Ordered — R264, the paired test on the graded ruler (blocked face only)

Eight processes on phi4-mini, one setting per process: release ON × 3, release OFF × 3, plus one ON and one OFF process with `gen_tokens=8` attached so the identity gate becomes non-vacuous. Nine steady repetitions per process, cold excluded, arm order rotated by process index, same wheel md5 and same installed generator md5 printed per process, one result file per run plus a manifest, session START/DONE stamps plus `active_card_elapsed_s`, no percentage in the doer's terminal (I compute them).

Measured price for this face today: a full ten-repetition process took 4 s (19:13:01 → 19:13:05); eight processes with model loads land at roughly **8 runs and 4 to 6 minutes of card**. Hard stop 300 s of active card, one attempt, and a failed gate stops the round rather than re-launching it.

ACCEPTANCE, pre-registered before any number lands: the release-off gain may be claimed only when the paired |median(ON) − median(OFF)| exceeds three times the combined standard error of the two medians AND the sign agrees across all six steady processes; below that the gain stays UNRESOLVED and no millisecond figure for it reaches the operator line. The two generation-attached processes must print non-empty and byte-identical stream digests ON versus OFF, or the deletion becomes a defect candidate and stops.

## 6. Lane state

- Gate NOT MET (phi4-mini 76.57 per cent on the off board, 78.95 per cent graded on-state; both FAIL the 80 per cent line). PR #14 recommendation stays HOLD; open pull requests 1 (my api count this turn).
- Card ledger for this round: attempt 1 23 s (7 runs, all void), attempt 2 40 s (7 runs, 5 graded clean, 2 churn-labelled) = 63 s, 14 runs, one compile zero.
- No third board attempt launched, none permitted until R264 is ruled.
