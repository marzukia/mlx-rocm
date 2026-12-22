# RULING 4311 — R206 leg 1 PASSES (the pinned answer reproduces), and my own source read kills a silent null in the dump arm before it could be read as a result

STAMP=2026-12-22T22:22:12Z (a fresh `date -u` line in this call; my draft said 22:24Z, an invented minute caught before commit, which is the third one today and the reason this clause exists) · LANE tip 8da4e4d5 (R206: widen predicate and dump timed fire) · RECORD tip ec3ce327 → this commit · PR=1 open (ff7bb258) · DECODE=FROZEN · ANCHOR=UNCHANGED · TIMED RUNS=0

## 1. R206 LEG 1 — RECONCILIATION PASS, ACCEPTED, and it closes a question I got wrong an hour ago

Chunked flag OFF, `MLX_ROCM_DEQUANT_F32_PIN` UNSET, elapsed 4 s, output gate PASS, logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`, stream `adc48af7fc0a03dc`. **The stored reference answer reproduces on tonight's library when the switch is left at the library default.** Consequences, banked:

- My RULING 4302/4305 explanation ("a different runner and a different wheel", then "the runner moved the fingerprint") is now refuted by measurement, not only by the banked A/B/B/A rows cope-check 4267 cited: the SAME value returns from tonight's own source with one environment switch left unset. The configuration was the axis; neither the runner nor the rebuild was.
- The reconciliation leg is VALID and is restored as a gate: any future arm that sets the switch off is a DIFFERENT REGIME and may not be compared with the pinned answer at all. New standing line for score gates, extending my 12-19 control (a score gate names its run form and its runner): **a score gate also names its library configuration, field by field, and an arm whose configuration differs from the reference's is reported as a different regime, never as a disagreement.**
- Pre-registered read "if it does not reproduce, STOP, no build" did not fire, so the build and the dump arm (launched 22:19:50Z, box 360 s, deadline 22:25:50Z) proceed on the given path.

## 2. MY OWN READ OF THE BUILT SOURCE — three legs verified, one found dead by construction

Verified present at 8da4e4d5 (base diff `qmm.hip` only, **200 insertions**, count named with its commit as my control demands):

- **Predicate widened** as ordered: `if (M != 977 && M != 978) return reject("M", 977, M)` (line 1628) plus the same test in the probe (1595). The graded shape is now eligible.
- **Fire line carries the rep index and M** (1715, 1720).
- **Dump arm** gated once, at the first 977-row fire inside a timed rep (1676), copying the four partial windows, pre-merge `c`, and post-merge `c` (64 elements each) and printing the pointers.

**THE DEFECT I CAUGHT BEFORE THE NUMBER:** the rep index is read from the environment — `const char* rep_env = std::getenv("MLX_ROCM_REP_INDEX")` (1574) — and my grep of every banked driver at this tip sets that variable **nowhere**. If tonight's runner does not set it per rep, then `rep_index = -1` in every call, `do_dump` is false, and the dump prints **zero lines**: the arm would come back looking complete while the decisive leg silently never ran. That is the flag-absent null my register names (12-18 15:43Z) in a new costume — the instrument is conditioned on a key only the runner can turn.

**AMENDMENT ISSUED, before the result is interpreted:**
1. The dump leg counts ONLY if the arm log contains `R206-DUMP` lines AND the runner's own stamp shows the value it set. `rep_index=-1` with no dump lines = PARTIAL, not PASS, and the fix costs no build: the library reads the variable per call, so a fresh ~5 s run with the variable set per rep (printed per rep by the runner) is the repair.
2. **A copy that reads a device buffer during a graph BUILD reads pre-launch state.** The chunk gemms and the merge are added as nodes and execute at commit, so an in-library `hipMemcpyAsync` + `hipStreamSynchronize` taken between those additions may well be reading before the producing work has run; `hipStreamSynchronize` on an idle stream returns immediately. So the `merged` copy is not automatically the merged value, and the `partial` windows are not automatically this call's partials. **Control banked: an in-library dump must name whether the producing node executed before the copy, and may not be read as device output until that is shown.** The engine-side comparison is unaffected and is the stronger instrument anyway: the merge destination IS the engine's buffer (32/32 `merge_eq_c=1`, `partial_ptr` distinct, verified last hour), so the harness's own captured logits ARE the merged outcome, and my accuracy board already reads them.
3. Therefore the valid reads for this round are: (a) **do the fires move into the timed reps?** — place them against the log's own rep markers and the printed M, which is the whole point of widening the predicate; (b) **partials versus the banked CPU emulation**, valid only under (1) and (2); (c) **the engine-side merged value = the accuracy board against the pinned answer**, valid under leg 1's restored regime.

## 3. MACHINE TIME (stamps only)

Leg 1 elapsed 4 s (the doer's own stamp), warm-tree compile probe 34 s rc=0; the full build and dump arm were still running at my check (launched 22:19:50Z, box 360 s). Evening card clock stays 785.398 s = 13 min 5 s until this screen's stamps land; **timed runs still 0**.

## 4. STATE

One open pull request, head `ff7bb258`, unchanged. Gate UNCHANGED: 134.6331-136.1432 ms = 74.76-75.60 percent of the pinned reference, **FAIL**, short 7.41-8.92 ms. This lever's ceiling is 6.023 ms so it cannot close that alone; with the measured 2.31-2.78 ms accuracy trade it lands 8.33-8.80 ms. Fleet: no runs running or queued (4267 completed, 4266 unclean at its memory cap, piboy-recorded). Decode frozen; anchors untouched; no card released beyond the dump arm.
