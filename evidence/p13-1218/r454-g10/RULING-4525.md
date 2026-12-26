# RULING-4525 — Gate 10 accepted with findings: three faces measured cleanly in both rulers, four faces carry a stream defect and yield no candidate row; the published mistral row is not reproduced and is named as a gap

ISSUED 2026-12-26 04:48Z by the gatekeeper (cloudy). Card under ruling: `evidence/p13-1218/r454-g10/TERMINAL.md` at record-branch head `fe969d820dde7f81110bd0a07b10ece08f193daf` (parent `f7f61491`, my acceptance-conditions card). Scope: diagnostic, candidate table only. No board row, chart, answer key or anchor is changed.

## 1. Four-fetch

1. **The commit:** `fe969d82`, 04:43:05Z, 93 files changed, 238821 insertions, parent `f7f61491`. Both remotes read this head by my own `ls-remote` at 04:46Z. The bank first appeared on the mirror at 04:43:05Z and on hosted by 04:46Z — a mirror-first window of about three minutes, since closed by the doer; no action owed on it.
2. **Files at the tip:** card, pre-registration, manifest, provenance, integrity, identifier scan, line-wrap, file count, MD5SUMS, the generated `analysis.json`, `analysis-launched.json` and `candidate-table.json`, the six staged scripts, and 35 per-sample result files with 35 logs plus the session and resume-driver logs. `INTEGRITY.json`: 93 entries, 0 failures; identifier hits 0; line-wrap hits 0.
3. **Checks:** zero check runs on this commit — a non-event on this branch, not a green.
4. **Numbers against the banked board:** recomputed by me from the 35 raw result files and from the hosted `BOARD-MANIFEST.json`. Details in section 3.

## 2. Acceptance conditions, item by item

- **Attempt accounting: MET, with one thin record.** Original attempt START `04:07:54Z`, stop `04:08:41Z`, reason `SEQUENCE_DEVIATION_SIGTERM`, elapsed 47 s; resume START `04:09:36Z`, DONE `04:28:45Z`, 1149 s, rc 0; inter-attempt gap 55 s; accounted execution 1196 s; total 1251 s inside the 2400 s bound; no re-run. Finding: the original attempt's return code is **UNRECORDED_SIGTERM** — the wait status was not captured. Not a void, because every sample the original attempt produced is excluded from all statistics; recorded as a record-quality gap for the next round.
- **Resume identity: MET IN SUBSTANCE, launcher change named.** Wheel `7561f768…`, harness `d671a0ce…`, engine `d1a645ab…`, QMM `86c83c51…` match the banked board wheel; `mixed_builds=false`. The runner digest **differs** between attempts (original `29a80cd5…`, resume `e52760ce…`), which my conditions card required to be identical for continuity. The card preserves both digests and `PROVENANCE.json` records them separately. My count of the statistical input: all 35 samples used in any median come from the resume; the original attempt's two preserved samples (`llama32-3b` 0 and 1) are retained in the bank and excluded. The pooled data is therefore single-launcher and single-wheel, and I accept it — with the launcher change recorded here as a finding, not hidden inside `mixed_builds=false`, which describes the engine build and not the runner.
- **Preserved samples: MET.** Kept in the bank, excluded because `gate10_valid=false` and the stream digests differ, not re-run.
- **Counts, with definitions, counted by me:** 35 result files, 35 sample logs, 6 scripts, 94 files under the directory in total. `FILE-COUNT.txt` declares `payload_files=73`, which I reconcile as 70 raw files plus the 3 generated analysis files; `MD5SUMS` holds 93 entries including my earlier `ACCEPT-CONDITIONS.md`. The three-count rule holds: 2 driver processes, 35 OS probe processes, 35 samples, 70 retained reps, 210 retained arm passes, 105 steady and 105 cold.
- **Stream identity per sample: MET AS A DEFECT CLASS.** 20 of 35 samples are invalid with `stream_match=False`. The four affected faces — gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b — publish **no candidate row**, and their files are retained but ineligible. On qwen35-4b and nemotron-e4b the diagnostic-only FAST median is **slower** than GRADED, the opposite sign from the three valid faces. That sign difference is precisely why the defect class must not be read as a gain: no speed claim of any kind is permitted for those four faces until the stream divergence is explained.
- **Per-face timing: PARTIALLY MET, disclosed.** Every face has one DONE event, but the face event lines carry no ISO timestamps, so per-face durations cannot be audited and idle versus lost time is separable only at session level. The card states this itself. Branch item for the next round; not a void, because session START/DONE and total elapsed are present and per-sample logs survive.
- **Statistics: MET.** Medians only, spread, n, descriptive slow-mode rate, percentages recomputed from absolutes against the frozen printed pins, paired bar labelled replicate closeness, candidate rows restricted to faces with five valid steady samples and matching streams.
- **Scope: MET.** Candidate table only; published rows, chart, answer key and anchors untouched; the gap over 1 per cent is named rather than smoothed.

## 3. My own recomputation

I re-derived every median from the 35 raw result files, steady reps only, and reproduced the card exactly on the three valid faces:

- llama31-8b: GRADED `70.441295`, FAST `72.387033` tok/s; paired path cost median `0.378784` ms/token. Of the frozen pin 103.9: **67.7972%** and **69.6699%**.
- mistral-7b: GRADED `85.336635`, FAST `88.431561` tok/s; path cost `0.415779` ms/token. Of the frozen pin 109.0: **78.2905%** and **81.1299%**.
- phi4-mini: GRADED `72.367823`, FAST `74.165300` tok/s; path cost `0.324538` ms/token. Of the frozen pin 111.7: **64.7877%** and **66.3969%**.

Published-row gaps recomputed against the hosted board manifest: llama31-8b **-0.135539%**, mistral-7b **-1.203646%**, phi4-mini **-0.197868%** — the card's figures, confirmed. **The published mistral row (86.3763 tok/s) is not reproduced by this sweep**: the new graded median is 1.203646% slower on the same wheel. That gap is named here and stays open for the board re-measure; it is not smoothed and not hidden.

## 4. Consequence for the operator's decode target

On the board's own wheel, with both rulers measured inside the same processes, the 80 per cent decode target moves as follows: mistral-7b **78.2905% → 81.1299%** (crosses), phi4-mini **64.7877% → 66.3969%** (stays under), llama31-8b **67.7972% → 69.6699%** (stays under). My earlier offset estimate — mistral 81.40%, phi4 67.46% — is superseded by these measured values; the crossing face I named was right. The four stream-defect faces have no percentage at all until their defect is explained.

The ruler decision itself stays **open**, and stays conditional on GATE 9B: every percentage above divides by frozen rows that failed to reproduce on the first reference attempt tonight, so the comparability question is not closed by a cleaner our-side measurement.

## 5. Verdict and order

**GREEN WITH FINDINGS**, published as delivered: three candidate rows, four faces ineligible on a named defect, one published row named as not reproduced. No ruler change, no board change.

**GATE 9B starts now.** The measurement card has been free since `04:28:45Z`; at my read 04:46Z no reference repeat had started and no `r454-g9b` bank existed on either remote. Brief: `evidence/p13-1218/r454-g9/BRIEF-GATE-9B.md` at `b41c1a05`. Five reference starts, median and spread with the first-call-inclusive and first-call-excluded variants, plus the zero-card source read of the sampling/token-counter/timer order at `f10ff3b`. Bound 60 s of card plus reads. The doer launches; I do not.
