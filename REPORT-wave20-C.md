# WAVE-20 C — Harness soundness of the s5-2 run9c terminal FAIL

Reviewer 3/3 (harness angle). Fresh adversarial, zero-GPU: record + code reads only
(git history, guest-a record files, build/ctl/trace logs, kernel trace CSVs,
clock samplers, lib md5 scan). No GPU work, no record mutation.

Card: `card-2026-1129-run9c-residual-structure-ab3-terminal-kill.md`
@ b9125fe on `s5-2-run9c-residual-structure` (all 6 remotes at 5e5113e, one
persona-scrub commit apart from the card — no content delta).

## Verdict

**PASS — harness sound.** The card's terminal FAIL stands on measured ground on
both gates. Defects F1-F12 below are record-accuracy carry items for the
re-fire; none overturn the verdict.

## Scope checks

### 1. Determinism re-fire protocol (gates 1a-1d)

**1a protocol variables (ab3 vs refire fix legs) — none moved.**
- Same harness file `c7flipab/c7leak-r7.py` (mtime Nov 28 23:53, pre-session,
  unmodified), same env block
  (`env -u MLX_ROCM_RELEASE_SHADOW HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201
  MLX_KQFILE_MMQ_M1=1`), same `timeout 1500`, same box-clean protocol
  (pre/inter/post `kfd:free`, all legs clean).
- Harness VENV pin is NOT a shadowing hazard: `import mlx.core as mx` (line 16)
  executes BEFORE the `venv-r7` sys.path insert (lines 21-22), so the core
  library always binds to the launching venv's python; the insert only
  affects the `mlx_lm` model loader. No cross-venv core drift.
- Same prompt/prompt_sha256/seed 42/CH 256/greedy/4096-prompt-token across
  all sessions (verified in trace DONE-STATS and log AR lines).
- Caveat: `s9c-ab.sh` mtime is 10:12Z (edited moments before the ab3 session);
  no diff vs the 08:52-version survives. The 08:52 nohup shows the identical
  leg structure, and the refire script's `leg()` is line-identical. HYPOTHESIS
  level: no functional change; not verifiable from surviving records.
- **1b LIB provenance — sound.** Both A/B sessions post-date the 10:03:20Z
  rebuild of `f5e45820` (build3: tree copy 09:59:01, venv install + import OK
  10:03:29Z, LIB-MD5 stamped). ab3 start 10:12:38Z (4 min after); refire
  PROV preflight 11:50:04Z re-verified `d57d36c2` (s9b2) + `f5e45820` (s9c).
  The 08:52 session (08:52:08Z) ran on the pre-rebuild `89fa2af9`; its
  FIX-16 RC=124 (1500s timeout, 09:00:05->09:25:05Z) is correctly excluded
  from the md5 classification, and the session then aborted (last log line:
  `=== LEG BASE-64 START 09:25:25Z`, no RC) before the 09:58Z tree edit +
  10:03Z rebuild.
- **1c per-run lottery reading — sound, refutes the deterministic-config
  alternative.** Under identical config (same lib `f5e45820`, same harness,
  same env, same prompt) two runs at the same depth produce DIFFERENT fix
  outputs: 16: `e3f8adf0` vs `6d614d73`; 64: `6cbf4660` vs `0feac53d`;
  128: `23558e8f` vs `dfd20a18`. A deterministic-config effect would
  reproduce ONE alternate trajectory per config; three different fix
  trajectories at 16 (ab3 `yaha niginak...`, refire `yaha wjglHANDLE...`,
  plus the shadow trace `yaha ...`) plus the ab3-128 base-match rule out a
  single fixed alternate trajectory. Divergence is early: first token
  identical (`yaha`), second token flips to different tokens in each run
  (base `buildheat` vs ab3-fix `niginak` vs refire-fix `wjglHANDLE`) —
  consistent with per-run stochastic reduction order, not a late near-tie
  class. (Stochastic-reduction vs session-state-dependent are
  observationally equivalent in fresh-process A/B; the ledger cannot
  discriminate the two, but both read as per-run lottery.)
- Base arm bit-determinism verified on-box: `3848086972` x3 (ab3 WIP-SMOKE,
  ab3 BASE-16, refire BASE-16), plus `387b252b` (64) and `23558e8f` (128).
  "3/3 reproducible" = the three surviving on-box base-16 legs.
- **1d matched-clock gate — properly scoped.** The gate is listed separately
  from the MD5 gate and the md5 verdict does not depend on it; both arms'
  legs sample the same active clock class (sclk 3241-3369 in-window; mclk
  level 5 = 1258 present in every leg, dominant in most). The quoted class
  range is off (see F7).

### 2. GEMM trace recipe (2a-2d)

- **2a shadow recipe / one-run-per-arm — verified.** `s9c-trace.sh`: shadow
  path `MLX_ROCM_RELEASE_SHADOW=1`, SDK-injected rocprof 1.1.0, same
  harness/box protocol. One leg per arm: BASE-64 12:33:46->12:38:39Z,
  FIX-64 12:38:41->12:43:38Z (smoke: rows=5, dur_positive=5). Both arms
  bit-identical in the trace (`eb4aa060`, 64/64 steps, win_count 30400
  each). One-run-per-arm is a real single-shot limitation: measured control-
  bucket drift between the two runs is GDN_GEMM +2.74%, LMHEAD +5.33%,
  ATTN_GEMM +8.51% — i.e. the per-arm single-run error bar is of order a
  few percent. The verdict sign is nevertheless pinned by the uninstrumented
  face: 5 clean pairs all +7.0-7.9% (F2/F11), same direction as the
  instrumented +8.26%. The card's cross-leg consistency argument rescues the
  sign; the magnitude carries the control-drift caveat.
- **2b bucket attribution of kqfg kernels — the card's mechanism text is
  mislabeled (F1).** Measured from the trace CSVs + window join:
  - The skipped work is the `mmq_quant_in_q8_1_mmq` quant kernel: 408 ->
    261 launches/step (-147/step, NOT ~195), raw time 4119.6 -> 2424.9
    ms/step.
  - The 2653 ms/step kernel is `kqfg_gemm_kernel` — the GEMM itself, and it
    is UNATTR (falls outside all window joins, both arms, 6528/3073 rows).
    It is NOT "x-quant work inside the GEMM buckets".
  - The quant kernel's rows land ~48% in the `G|?` window (bucket
    GEMM_OTHER) and ~35% in GDN_GEMM windows; the quant component of
    GEMM_OTHER is only 1.7 -> 0.9 ms/step. So lever-1's reduction is NOT
    visible as a GEMM bucket gain — the card's conclusion holds, its
    stated reason does not.
  - No `streamed`/`file` kernel names appear in either arm (mul_mat_q
    23039/3073 and kqfg 6528/3073 counts identical); lever-2/3 work is
    indistinguishable by kernel name — bucket-level attribution is the only
    basis available.
  - The in-session attribute pass crashed (IndexError, 12:43Z); the script
    was patched (mtime 13:13Z) and re-run (attr.json 13:17Z). The card's
    bucket numbers match the re-run output exactly (647.167 / 700.642 etc.).
- **2c host-side skip visibility — see F1/F9.** The skip IS visible in the
  trace as a launch-count delta (9408 rows) in GEMM_OTHER; the card's claim
  that it is invisible is wrong in the kernel-count sense, right in the
  bucket-time sense (0.8 ms/step of a 647 ms/step bucket).
- **2d 128 HBM tail exclusion — consistent.** The base-128 leg
  (p50 1505.936, min 1146.420, max 1608.585) is flagged HBM-pressure and
  excluded from every speed face; no verdict face uses 128 speed numbers
  (verdict cites the trace 64 face + the 16/64 uninstrumented ratios only).
  Using the 128 leg for the MD5 face is valid: token identity under greedy
  is a function of the numeric trajectory and is clock/pressure-invariant;
  the leg's min (1146.42) sits in the 16/64 base band, so the tail is
  timing (stall), not a compute change.
- Bonus (F10): the fix lib is bit-identical to base under the SHADOW
  recipe (trace run) but per-run-variable under the release path — the
  divergence is release-path specific. Diagnostic signal, folded by the
  card into the lottery evidence (valid either way).

### 3. Salvage timeline (kill 10:45:58Z vs "completed before kill")

- ab3 session: 10:12:38Z -> 10:47:38Z, all 7 legs RC=0. The last leg's
  `LEG-FIX-128-RC=0` was recorded AFTER the 10:45:58Z kill (its boxcheck
  echo is 10:46:57Z); the session settled ~100s after the kill. The
  "completed all seven legs before the kill" phrasing is off by 57-100s
  for the final leg (F4).
- No data risk: the detached ab3 process (own flock holder) was not in the
  killed run's process tree; FIX-128.log is complete (md5 full, clean-exit
  marker, leak line), and the SUMMARY block was emitted at session end.
  No mid-flush loss.
- The "venv-s9c finishing" attribution at kill time is a mislabel: the
  CTL builds (10:34:55-10:44:04Z) targeted separate `venv-CTL-*` (never
  `venv-s9c`), had ALREADY finished 119s before the kill, and FAILED
  (empty LIB-MD5, `ModuleNotFoundError: No module named 'mlx'` for both
  CTL-Dedup and CTL-Stream, empty wheel temp dirs). The work actually
  finishing at 10:45:58Z was ab3's final leg.
- Kill did not touch lib/wheel state: no build was running at 10:45:58Z
  (last build ended 10:44:04Z); venv-s9c md5 chain intact (F5).

### 4. 128 HBM tail exclusion — see 2d. Consistent.

## Findings

- **F1 (MEASURED).** Card's GEMM-bucket mechanism text is mislabeled:
  2653 ms/step is the kqfg GEMM kernel (UNATTR, not in any bucket); the
  skipped x-quant kernel is `mmq_quant_in_q8_1_mmq`, 408->261 launches/step
  (-147, not ~195), raw 4119.6->2424.9 ms/step, of which only 1.7->0.9
  ms/step sits in the GEMM_OTHER bucket. Card's conclusion (reduction not
  visible as bucket gain) holds; its reason does not. Carry corrected text.
- **F2 (MEASURED).** "GDN_GEMM / ATTN_GEMM / LMHEAD track within 2-8%" is
  inaccurate: measured drift GDN +2.74%, LMHEAD +5.33%, ATTN_GEMM +8.51% —
  the ATTN_GEMM control drift exceeds the lever face's +8.26%, so "the
  lever's own face is the outlier" is unsupported. Single-run-per-arm
  error bar is of order a few percent; sign is pinned by the
  uninstrumented face.
- **F3 (MEASURED).** "10:03:20Z rebuild of the same 3-lever tree state" is
  inaccurate: `mmq.cuh` + `mmq-vec-dot.cuh` were modified 09:58Z (after the
  08:47Z 89fa2af9 build, before the 09:59:01Z f5e45820 tree copy); build2
  vs build3 file md5s: vecdot f453fe3b->504f167c, mmq 6eca7a12->55e87853,
  qmm/kqfg identical. 89fa2af9 and f5e45820 are NOT the same tree. No
  classification impact (the 08:52 leg is excluded); carry the 09:58Z edit
  into the record.
- **F4 (MEASURED).** Salvage phrasing defect (see section 3): "completed
  before the kill" off by 57-100s for the final leg; "venv-s9c finishing"
  mislabeled (CTL builds, separate venvs, already finished, failed).
  Record complete and intact.
- **F5 (DERIVED).** ab3 carries no in-log PROV lib-md5 line; fix-lib
  identity `f5e45820` is established by chain: build3 venv install +
  stamp 10:03:29Z -> no writer to venv-s9c between 10:03:29Z and
  11:50:04Z (CTL builds use separate venvs; the ctl failure state proves
  they never touched s9c) -> refire PROV 11:50:04Z -> current venv md5
  still `f5e45820`. Sound, one step removed from a direct stamp.
- **F6 (MEASURED).** The 08:52 leg logs (WIP-SMOKE 1134.16 / BASE-16
  1142.13) were overwritten by the ab3 session (same labels, same outdir,
  mtime 10:12-10:47Z); the 08:52 face survives only in the card ledger.
  Not load-bearing: base 3/3 verified on-box (ab3 x2 + refire x1).
  89fa2af9 unrecoverable confirmed: absent from every `libmlx.so` on the
  box (full md5 scan), wheel overwritten in wheelout-s9c. The banked six
  (cdb74a57, 461473a3, bfbb8b01, 6969f668, 296cb376, d57d36c2) all still
  on box; f5e45820 distinct from all six.
- **F7 (MEASURED).** sclk class quote off: card "3337-3384 Mhz"; measured
  in-window 3241-3369 (no sample reaches 3384). mclk 1258 (level 5)
  present/dominant in every leg. Class-consistency claim itself holds;
  gate properly scoped to the speed face.
- **F8 (MEASURED).** Per-run lottery reading verified (see 1c): identical-
  config two-runs-differ at 16/64/128; early token-2 divergence with three
  distinct fix trajectories at 16; base arm 3/3. Deterministic-config
  ("one alternate trajectory") hypothesis refuted.
- **F9 (MEASURED).** Host-side skip IS visible in the trace as a launch-
  count delta (9408 quant rows, -147/step) in GEMM_OTHER; only its time
  contribution (0.8 ms/step) is sub-bucket-noise. The 12:43Z in-session
  attribute crash + 13:13Z script patch + 13:17Z re-run are not stated in
  the card; card numbers match the re-run output.
- **F10 (DERIVED).** Shadow vs release contrast: fix lib bit-identical to
  base under the shadow recipe (trace, `eb4aa060`) but per-run-variable
  under the release path — divergence is release-path specific. Useful
  diagnostic signal for the re-fire (e.g. a release-path-only isolation
  leg).
- **F11 (MEASURED, minor).** Uninstrumented delta range: card "+6.9-7.8%";
  measured pairs +7.00/+7.82/+7.45/+7.78 (plus +7.87 vs WIP-SMOKE). No
  6.9 appears; correct range 7.0-7.9%. Immaterial to the verdict.
- **F12 (DERIVED).** 128 exclusion consistency verified (see 2d): no verdict
  face uses 128 speed; 128 md5 use is valid (clock/pressure invariance of
  token identity; tail = timing, min in the 16/64 base band).

## Bottom line

Both gates are soundly constructed and their inputs are traceable to
surviving records: (1) the MD5 gate's determinism classification rests on
verified same-lib/same-harness/same-env re-fires with a correctly excluded
pre-rebuild leg and a base arm that is on-box bit-deterministic; the
per-run-lottery reading is the only one consistent with the data. (2) The
GEMM face's sign is pinned by the uninstrumented face (5 pairs, +7.0-7.9%),
with the trace face a properly scoped one-run-per-arm measurement carrying
a measured control-drift caveat. F1-F12 are carry items for the re-fire
record; none overturn the terminal FAIL.

## Check lines

- format: no repo python files touched (report is markdown only);
  `uv run ruff format --check .` = "107 files already formatted" (no changes).
- CI state: n/a (no CI run from this session; zero-GPU record review).
- persona-leak: no persona names in this report; self-count of persona
  strings in report = 0.
- line-wrap: no repo line-wrap detector found; self-check of this file:
  max line length 83 chars, 0 lines > 100 chars.
