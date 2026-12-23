VERDICT: WEAK

The HOLD direction follows. The audit is not HELD because several load-bearing assertions need correction or a stronger label.

Audit basis: read-only inspection of marzukia/mlx-rocm candidate/r242-repeat-control at 610b71020aa17ae09bb3969d31fe2d8dbfbc894d, verified on GitHub and the fleet mirror. Cloudy's amendment names ancestor 5a7e86e642a03bbb7e856bb7d79e2ef61d9a6518; the current tip is newer. No GPU run, build, model load, anchor change, or vLLM touch was made. This amendment is a content commit on candidate/r242-repeat-control.

Denominator: the excluded frozen Phi-4-mini anchor supplies 978 tokens at 9,609.1 tok/s. Parity wall = 978 / 9609.1 * 1000 = 101.778522 ms. Percent = (978 / wall_seconds) / 9609.1 * 100. The 80 per cent line is 127.2232 ms.


## Per assertion


### A1 - R252 execution: YES

- Source: evidence/p13-1218/r252-env-state-control/attempt1/E1.json, E2.json, E3.json and E1b.json, fields rc, identity.status, death_list and library_md5.
- Finding: all four arms have rc=0, identity.status=MATCH and death_list=[]. E1, E2 and E1b use wheel 637ff91e27b1ed966bec41335bd6e674; E3 uses 2c9dfd4e5611b5defd39e3d745d4c95d.

### A2 - Bank integrity: PARTLY, WITH A HISTORICAL FAILURE NOW REPAIRED

- Source: an independent archive of a5eff694, the current MD5SUMS files, path-scan.json and line-wrap.json.
- Finding: at a5eff694 the R252 bank has 38 OK, 0 FAILED, 46 files and wrap rc=0. At afb41ade it had 38 OK, 1 FAILED and 47 files because c48e75d changed RULING-4369.md without refreshing the checksum. At current 610b7102 the refreshed manifest has 39 OK, 0 FAILED and 47 files. The current R253 bank has 57 OK, 0 FAILED, 65 files and wrap rc=0. Independent scanning of the R252 and R253 banks returned zero identifier hits.

### A3 - Medians and standard errors: YES

- Source: the raw walls_ms arrays in the four R252 arm JSON files.
- Finding: n=9 per arm gives E1 median 140.915055 ms, SE 1.896698; E2 144.034481, SE 1.638687; E3 128.724867, SE 1.291401; E1b 143.965320, SE 1.679121. The quoted figures reproduce.

### A4 - Read (a) fires: YES, AS A BRANCH ONLY

- Source: BRIEF-R252.md READS and the E1/E2 raw arrays.
- Finding: |E1-E2| = 3.119426 ms, exceeding both 1.896698 and 1.638687 ms. The pre-registered branch fires. This does not identify the cause of the difference.

### A5 - Mitigation attribution: YES WITH A SESSION-LABEL CORRECTION

- Source: R252 arm JSON files, analysis.json environment_diffs, and attempt1/session.log lines 11, 115 and 128.
- Finding: E1-E1b = 3.050265 ms and E2-E1b = 0.069161 ms. The same-environment repeat undermines a simple mitigation attribution. However, E1 and E1b are in the same R252 session, not different sessions; the session log has one START at 11:45:42Z and one DONE at 11:46:25Z. The defensible label is ATTRIBUTION_NOT_IDENTIFIED, not proof that the mitigation has no effect.

### A6 - Candidate environment invariance: NO

- Source: R251 H1/H2/H3 raw walls and cache_paths, plus R252 E3 raw walls and environment_diffs.
- Finding: the candidate central estimates differ by 0.184147 ms, but they come from different sessions and different redirect settings. R251's three process medians span 1.008059 ms; E3's own nine-wall span is 12.370439 ms. The agreement does not prove environment invariance or exclude instrument-state contamination. An in-session candidate ON/OFF pair is still missing.

### A7 - Clean-state drift: PARTLY, CONFIRMED IS TOO STRONG

- Source: R250 attempt1/dry-run.json and results/C1-control-window-A-phi4-mini.json, plus R252 E1.json.
- Finding: R250's resolved environment has no cache or temp redirect variables, supporting the OFF label. C1 median = 138.006101 ms and E1 median = 140.915055 ms, so the difference is 2.908954 ms; E1 is 2.048955 ms above 138.8661 ms. But C1 and E1 are single-process arms with spans 17.479771 and 18.487019 ms. The arithmetic follows; a confirmed drift mechanism does not.

### A8 - Published measured verdict: YES AS A MEASUREMENT LABEL

- Source: R251 H1/H2/H3 raw walls and R252 E3 raw walls; the frozen denominator above.
- Finding: R251 candidate mean = 128.909014 ms, sample SD across three process medians = 0.550875 ms, SEM = 0.318048 ms. Rate = 7,586.746 tok/s = 78.953767 per cent. It is 1.685814 ms above the line, or 5.300509 SEM. E3 = 128.724867 ms, rate = 7,597.600 tok/s = 79.066714 per cent, 1.501667 ms above the line, or 1.162820 SEM. The FAIL label for R251 and UNRESOLVED label for E3 follow the stated three-SE rule; neither is a measured pass.

### A9 - Projection and headline move: PARTLY, WITH AN ARITHMETIC SLIP

- Source: R252 E1/E3 raw walls, the 134.6331 ms bank value, and R251 paired differences.
- Finding: E3 - (E1 - 134.6331) = 122.442912 ms. With the named denominator this is 7,987.396 tok/s = 83.123246 per cent and clears by 4.780288 ms, not the quoted 7,986.6 tok/s and 83.11 per cent. The R251 projection is 121.687843 ms = 83.639022 per cent, so the derived estimate moves about 0.52 points. The subtraction is a labelled projection, not a measurement; it assumes control drift transfers to the candidate. The move must be shown as an amendment, not silently replace the sent number.

### A10 - Publication status: PARTLY

- Source: R252 control arm JSON files, R250 C1, and R253 L2-4.json.
- Finding: R252's own controls are all outside 131.9404-138.8661 ms, so MILLISECONDS_ONLY and board UNSETTLED follow under Cloudy's rule. The words no control median today are too broad: R250 C1 and R253 L2-4 at 138.058884 ms are inside the band. The band and nine-repetition protocol are Cloudy definitions, not operator rulings. They can constrain publication but cannot change the operator's absolute gate verdict.

### A11 - HOLD recommendation: YES

- Source: the measured candidate arms above, R253's control-only design, and the current R254 still-unnamed list.
- Finding: HOLD is the conservative and supported call. Both measured candidate central estimates remain above 127.2232 ms. The projections are derived, R253 ran no candidate arm, and the candidate's own ramp and between-process spread remain unmeasured. The evidence does not support shipping a measured pass.

### A12 - Pooled leg-1 fit and STEP shape: ARITHMETIC YES; LABEL SUPPORTED-ONE-ARM / STEP

- Source: r253-drift-structure/attempt1/leg1-wall-arrays.json.
- Finding: L1A slope = +0.305767 ms/rep, SE 0.082435, t = 3.709195; L1B = +0.153420, SE 0.085888, t = 1.786282. A common-intercept OLS fit over all 54 steady repetitions gives +0.229594, SE 0.059338, t = 3.869250. Only L1A meets the pre-registered |t| >= 3 test. L1A's half-median difference is 2.973108 ms, below 3 ms, so Cloudy's phrase both tests is also wrong even though the disjunctive read fires. Two process arms are not 54 independent process replicates. Use SUPPORTED-ONE-ARM, not CONFIRMED.
- STEP amendment: recomputing from r253_repetitions shows the first steady repetition is faster than the median of later steady repetitions in 10 of 10 arms; first-minus-later-median ranges from -12.101599 to -5.346260 ms. Excluding rep 1 leaves only L1A with |t| >= 3 (t = 3.043106); L1B has t = 0.952057 and all eight L2 arms are below 3. The dominant shape is STEP with residual within-arm drift UNRESOLVED, not a confirmed linear ramp.

### A13 - Leg-2 statistics and resolution: STATISTICS YES; CONCLUSION STRONGER THAN THE DATA

- Source: the eight L2 arm JSON files and their raw walls_ms arrays.
- Finding: the eight process medians have mean 140.262917 ms, sample SD 1.811029 ms, SEM 0.640296 ms and span 6.312026 ms. Seven of eight are outside Cloudy's band; L2-4 is inside. Within-arm spans are 10.954231-14.532794 ms. These data support rejecting a single absolute control median as a stable pass/fail ruler at a 1.5-1.7 ms gap. They do not establish a universal instrument-resolution floor or prove that only one design can ever be admissible. The conclusion only an in-session position-matched paired design is admissible is stronger than the data; the supported wording is required for a defensible grade at this gap.

### A14 - Stability asymmetry: OBSERVED DIFFERENCE ONLY

- Source: R251 H1/H2/H3, R252 E3, R253 L2 arms, and current R254 RESULT STEP 2 and the still-unnamed list.
- Finding: the 0.184147 ms cross-session candidate difference does not license a general asymmetry claim. The candidate has unequal process counts, different sessions and environments, and within-session spans larger than the difference. The control span is 6.312026 ms, but that is not a position-matched candidate/control experiment. Current R254 also records an identical qmm blob at control and candidate heads and leaves the session-level state and candidate between-process spread unnamed. The word asymmetry is therefore a lead, not a measured stability law.

### A15 - Projection range: REPRODUCED ONLY AS A TWO-CANDIDATE ENVELOPE

- Source: R253 L2 medians, R251 and R252 candidate central estimates, and the 134.6331 ms bank value.
- Finding: for candidate a and control c, the calculation is wall = a - (c - 134.6331), then percent = (978 / 9609.1 * 1000) / wall * 100. Using both candidate central estimates across all eight controls gives 81.109263-85.537473 per cent and mean 82.637077 per cent. Thus the printed 81.11-85.54 range is a two-candidate envelope, not one candidate projection. Using only the R251 candidate gives 81.109263-85.405298; using only E3 gives 81.228466-85.537473. Using the mean control instead of the eight corners gives 82.559365 per cent for R251 and 82.682872 for E3; using the median control gives 82.398960 and 82.521986. A position-matched pair is the appropriate drift term, not an unpaired mean or median. Until that pair exists, every value is PROJECTION.

## Copes found

- Stale target: the amendment names 5a7e86e while GitHub and the mirror are at 610b7102.
- Historical stale checksum: the R252 bank failed one MD5 entry after the RULING-4369 edit; 610b7102 refreshed the digest and the current bank passes.
- Session mislabel: RULING-4369 calls E1 and E1b different sessions; the bank records one R252 session.
- Overstrong labels: environment invariance, confirmed drift, CONFIRMED position dependence and stability asymmetry exceed the evidence.
- Arithmetic and test-label errors: A9's rate and percentage, and A12's claim that both L1A tests fire.
- Invented gate: the publishing band and repetition protocol are Cloudy definitions, not operator orders.

## Refuted by example

- RULING-4371 and R254 STEP 2 refute a packed-read-only explanation: they record the same qmm blob at control and candidate heads and identify the flash_attention_wmma.hip Q-in-registers diff instead.
- R253 L2-4 refutes the unscoped claim that no control median today is inside the publishing band.
- R251's candidate process span of 1.008059 ms refutes treating the 0.184147 ms cross-session agreement as proof of stability.

## The gap

- No in-session candidate redirect ON/OFF pair.
- No candidate 27-repetition ramp and no candidate series of at least four spaced processes.
- No position-matched candidate/control pairs at matched repetition positions.
- Future banked-file edits must refresh the manifest in the same commit.

## Cheapest next test

- Run Cloudy's ordered R255 in-session, alternating, position-matched candidate/control design, including the 27-repetition arms, at least four spaced candidate processes, the residency discriminator, the forced-scratch-mode test and an in-session redirect ON/OFF pair. RULING-4371 prices 15 processes at 130-170 seconds of card with a 300 second hard stop and one attempt; this audit ran no new arm. If the candidate clears 127.2232 ms by more than three SE and the paired differences and step shape remain stable, the HOLD can be re-evaluated. If the candidate step or between-process spread exceeds the gap, HOLD remains and no projection may be promoted to a pass.

## Check lines

- Format and lint: pre-commit run --all-files at 610b7102 returned rc=1. clang-format, black and isort modified files; cmake-format passed. The scratch clone was restored, so no formatting change is retained from this audit.
- Line wrap: the R252 and R253 banks return rc=0. The card Markdown and HTML return rc=0.
- Identifier scan: the R252 and R253 banks return zero hits. The card returns zero hits.
- Worktree: clean after the content commit. No PR, build, GPU run or anchor change.
