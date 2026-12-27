# COPE-4633 - adversarial audit of RULING-4633 (R453c round-2 terminal, ticket 4645)

- DATE: 2026-12-27. AUDITOR: fresh xhigh session, off the gatekeeper's context. Read-only run.
- TARGET: RULING-4633 at record head 99f0c229; doer terminal TERMINAL-CARD.md at
  candidate/r453c-round2-wide 14f98032.
- METHOD: every figure recomputed from the banked files read this run, denominators named.
  Box scratch /var/tmp/r453c-4645 not reachable from this host (marked cannot-tell where it bites).

## VERDICT: HELD

All eight assertions re-derive from sources read this run (A5 box-venv leg and the A6
implicit-bias values are cannot-tell legs, both non-load-bearing). The ruling's
GREEN-WITH-FINDINGS stands. Two new findings the ruling did not catch (a doer-card
flag misstatement inherited by the four-fetch, and the packed-read config's moved
logits digest never surfaced), plus three minor number/denominator findings. None
contradicts a load-bearing assertion.

## PER ASSERTION

### A1 GATE 1 BIT-EXACT - YES (with a flagged caveat)

Sources read: gate1-board.json, gate1-candidate.json, gate1-board.log,
gate1-candidate.log, expected_pins.json (phi4-mini pr entry), gate2/session.log
(R70-OUTPUT lines, all 12 arms).

- phi4 logits `db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4`
  identical in both gate-1 arms and equal to the banked pr key (prompt
  `959d99f8.../978`); stream8 `adc48af7fc0a03dc` = banked pr stream_8; full
  stream `58e53916347f3df2` (identity_1token) identical in both arms. No digest
  move in gate 1, both arms rc=0 valid=True, no FAIL_C13. All re-derived.
- CAVEAT (new finding, see COPES 1+2): the recorded env of the gate-1 candidate arm
  shows `MLX_ROCM_PACKED_WORD_OUTPUT=""` (flag OFF) in both gate-1 arms
  (gate1-*.log R442-ENV-KNOBS). The doer card says "candidate arm
  (PACKED_WORD_OUTPUT=1)". The gate-1 candidate arm therefore ran the flag-off
  (materialised f32 word table) config. In the flag-ON (packed read) config the
  logits digest moves: phi4 `84b883eeb913...`, mistral `139ff183f5f4...`
  (gate2 session log, all 3 pairs each, deterministic), while the token streams
  stay banked-identical (s8 `adc48af7fc0a03dc` / `1f9c64a3064d39df`, s1
  `58e53916347f3df2` / `49ff49b9811b76cc`). The ruling's gate-1 wording ("score
  gate, phi4-mini, candidate wheel") is correct for the config actually measured
  (the pre-registered gate 1 is "new build, wrapper-on", default flag), so the
  gate-1 HELD stands; but the doer card's flag claim is wrong and the
  packed-config logits move is not surfaced to the operator by the ruling.

### A2 GATE 2 MISTRAL PASS - YES

Source read: gate2-analysis.json (mistral-7b block), gate2/session.log.

- 0.8 x 109.0 = 87.2 (lane line, correct 80% line on the lane basis);
  0.8 x 109.0225 = 87.218 (gen line).
- Candidate 91.8601 lane / 92.1673 gen; margins 91.8601-87.2 = 4.6601,
  92.1673-87.218 = 4.9493 tok/s. PASS on both bases.
- Paired diff mean -208.3377 ms/rep, paired 3-SE 14.535; ratio 208.3377/14.535
  = 14.33x. The ruling's 0.6968 ms/token = 208.3377/299 (299 decode steps for
  gen 300; denominator not named in the ruling; the JSON field
  "paired_diff_ms_per_token" actually holds the ms-per-rep values - see COPES 4).
- Model file bytes identical in both arms (4077395968); cache peak identical
  (8489271296). Re-derived.
- "4-bit mistral path identical across wheels": the flag-OFF mistral arm on the
  candidate wheel reproduces the banked pr key `99f46d9930f8...` bit-exact
  (gate2 session log, all 3 board arms), which supports path identity at the
  flag-off level. The candidate arm is measured on the wheel under test, so the
  PASS against the frozen anchor does not depend on the wheel-overwrite defect.
  The flag-ON mistral config was never compared against the board wheel
  (overwritten) -> cannot-tell, non-load-bearing for the PASS.

### A3 GATE 2 PHI4 MARGINAL - YES

Source read: gate2-analysis.json (phi4-mini block).

- 0.8 x 111.7 = 89.36 (lane line); 0.8 x 111.6745 = 89.3396 (gen line).
- Candidate 89.3349 lane / 89.5098 gen. Lane miss 89.36-89.3349 = 0.0251 tok/s.
  1.6 ms = (1/89.36 - 1/89.3349) x 511 = 1.63 ms (the card's 1.61 is within
  rounding of the per-run values). Untouched board-arm 3-SE 2.1844 ms;
  1.63 < 2.18. Gen pass 89.5098-89.3396 = 0.1702 tok/s. Sub-1-point on both
  bases; MARGINAL with the operator naming the ruler matches the pre-registered
  gate-0 branch and the acceptance line.

### A4 GATE 0 RESTATE - YES (minor sd misstatement)

Sources read: gate0-mistral.log (all 6 GATE0-REP lines + GATE0-SUMMARY),
mistral-7b-gate0.json (exact values), banked
evidence/p13-1218/r446-decode-battery/raw/.../mistral-7b-unprofiled-rep01.json.

- Cold rep 0 diff -683.118; steady reps 1-5 diffs 80.563/82.340/84.742/82.969/
  85.075; mean 83.1379 >= 25; RESTATE branch fired. Bias 83.138/300 = 0.27713
  ms/token (gen-token basis). Re-derived.
- Stream `49ff49b9811b76cc` = the banked r446 battery mistral stream (verified in
  the banked raw rep01 json) and = the gate-2 mistral s1 stream. Re-derived.
- SD misstatement (COPES 3): stated 1.9 (card) / 1.92 (ruling) vs the actual
  sample sd 1.8453 (population 1.6505) computed from the exact JSON values;
  "three-SE 5.7" = 3 x 1.9 vs actual 3 x 1.8453 = 5.54. No threshold impact.

### A5 WHEEL-SWAP VOID - YES (box-venv leg cannot-tell)

Sources read: gate2-analysis.json (wheel_md5 both arms), TERMINAL-CARD.md (NOTE),
RULING-4633 (F1).

- Both gate-2 arms wheel_md5 = `258678eab6483d3b2f47af7492474aee` (re-derived);
  the doer self-flagged the board-wheel overwrite (card NOTE). Box scratch
  /var/tmp/r453c-4645 not reachable from this host -> the "venv now carries the
  candidate wheel" leg is cannot-tell; the void stands on the wheel_md5 evidence
  plus the doer's own flag.
- f32 cost recovery 2.577/2.855750 = 0.90236 = 90.2% (2.577 = 1316.9912/511,
  511 decode steps for gen 512). The pre-registered "91.1% i.e. 2.6003" is
  internally inconsistent (0.911 x 2.855750 = 2.6016); the doer repeats 2.6003;
  moot, the measure is void.

### A6 F3 RESTATED PERCENTAGES - YES (core re-derived; exact implicit biases cannot-tell)

Source read: TERMINAL-CARD.md (restated block), anchor values from
gate2-analysis.json (111.67450024025287 / 109.02252223605194).

- 74.06/111.6745 = 66.32% (stated 66.45, mismatch); 74.21/111.6745 = 66.45%
  (stated 66.60, mismatch); 93.93/111.6745 = 84.11% (stated 84.27, mismatch);
  94.11/111.6745 = 84.27% (stated 84.44, mismatch). The stated phi4 percentages
  do not equal rates over the stated exact anchor. Re-derived.
- 88.42/109.0225 = 81.10% -> 81.11; 88.94/109.0225 = 81.58% -> 81.58: the
  mistral rows are internally consistent. Re-derived.
- The stated bias 0.2771 (mistral-only) does not reproduce the restated phi4
  rows; the exact implicit-bias values (phi4 0.2688, mistral 0.3009) are
  cannot-tell (no original board decode-ms banked for re-derivation), but the
  core claim (restated board percentages not re-derivable from the stated
  inputs) holds.

### A7 F2 FLAG CLAIM - YES

Sources read: harness/f32_logits.py (candidate branch, lines 95-125),
TERMINAL-CARD.md, gate2-analysis.json, gate2/session.log.

- Line 109: `packed_flag = os.environ.get("MLX_ROCM_PACKED_WORD_OUTPUT", "0")`;
  line 117-121: `packed = packed_flag == "1" and w_src.dtype == mx.uint32 and
  hasattr(holder, "scales")`; line 123: `w32 = None if packed else ...`. The
  variable is read and toggles the harness read path.
- Doer card: "the MX_R452_PACKED_WORD_OUTPUT env var is record-keeping only (not
  read by the code)" - wrong name and wrong claim.
- Paired diffs prove the toggle: phi4 -1316.9912 ms/rep, 3-SE 11.2743 ->
  116.8x; mistral -208.3377, 3-SE 14.535 -> 14.33x. Re-derived.

### A8 C4 TREATMENT - YES

Sources read: TERMINAL-CARD.md (NOTE), RULING-4633 (F1), gate2-analysis.json.

- The doer voided the affected measure ("NOT a valid wheel-swap measure"), not
  carried with caveats as a pass. The remaining measures are not affected: the
  candidate arm is measured on the wheel under test (the correct config for a
  candidate-arm measurement); gate 1 compares against the banked key (not against
  the board-arm rate); gate 0 ran on the candidate wheel as pre-registered.
  GREEN-WITH-FINDINGS rather than whole-terminal VOID is defensible.

## COPES FOUND

1. THE LABEL THAT CLEARS A FAILURE (minor, doer card, inherited by the ruling's
   four-fetch #4): TERMINAL-CARD.md gate-1 section says "candidate arm
   (PACKED_WORD_OUTPUT=1)" but the recorded env (gate1-candidate.log
   R442-ENV-KNOBS) shows `MLX_ROCM_PACKED_WORD_OUTPUT=""`. The gate-1 candidate
   arm ran the flag-off config. The ruling's own gate-1 wording ("candidate
   wheel") is correct and does not depend on the flag, so the gate-1 HELD
   stands; the misstatement should have been caught in the four-fetch.
2. THE GAP THE RULING DID NOT SURFACE (bordering on a clearing label): the
   packed-read (flag-ON) config - the candidate's headline configuration -
   produces moved logits digests vs the banked key (phi4 `84b883eeb913...`,
   mistral `139ff183f5f4...`, gate2 session log, all 3 pairs each,
   deterministic) while the token streams stay banked-identical. The ruling's
   "the named K-reduction construction risk did not fire" is true only for the
   flag-off (dequantise-then-multiply) surface, which is the pre-registered
   gate-1 comparison surface; the packed-config logits move was never put to the
   operator as the brief's "answer as a surface question with the digests
   attached". Non-load-bearing for the verdict (the score, i.e. the token
   stream, is banked-identical in the packed config), but it belongs in the
   findings list.
3. THE STALE NUMBER (minor): gate-0 sd stated 1.9 (card) / 1.92 (ruling) vs
   actual sample sd 1.8453 from the exact JSON values; "three-SE 5.7" vs actual
   3 x sd = 5.54. No threshold impact (83.138 >= 25 stands on the mean).
4. THE WRONG DENOMINATOR (minor): the ruling's 0.6968 ms/token uses /299
   (decode steps for gen 300) without naming the denominator; the JSON field
   "paired_diff_ms_per_token" holds ms-per-rep values (208.34 / 1316.99), a
   mislabelled field. The doer's 2.577 ms/token uses /511 (gen 512).
5. STALE NUMBER (minor, pre-existing in the brief): the pre-registered
   "91.1% i.e. 2.6003" is internally inconsistent (0.911 x 2.855750 = 2.6016);
   the doer repeats 2.6003. Moot - the measure is void (F1).
6. STALE HEADER (confirmed, already in the ruling as F6): MANIFEST.md header
   says `repo_head: 378103c8 (pre-scrub head...)` while the per-file hashes are
   the post-scrub set; spot-checked 2/42 hashes against the 14f98032 tip
   (gate2-analysis.json, TERMINAL-CARD.md) - both match. The manifest is valid
   at the tip; the header label is stale.

## HUNT-SURFACE RESULTS (items not in the assertion list)

- BUILD-LOG.md: single tree e19d9d65, parents 5708a002 + 391666ca, diff file
  list present. Consistent with the ruling's four-fetch #1.
- GATE0B-VERDICT-4643.md: ran on the banked board wheel 7561f768 (pre-build);
  delta 9.808716 tok/s = 955 SEM; slowdown 15.58% on the fallback basis (inside
  the code's documented 14-20%); both arms stream 58e53916347f3df2. Consistent
  with the ruling's gate-0b acceptance.
- gate2_run.sh: arm config board=0 / candidate=1 (MLX_ROCM_PACKED_WORD_OUTPUT),
  gpu.lock.1 flock, 3000 s session bound, 6 reps cold-excluded, per-run result
  files. Consistent with the recorded session.
- Single-holder claim: gate2/session.log shows one session 06:46:36-06:53:56
  (440 s elapsed), 12/12 result files, sequential arm runs under the gpu lock.
  Holds.
- 80% lines: 87.2 = 0.8 x 109.0 (correct on the lane basis); 89.36 = 0.8 x
  111.7 (correct on the lane basis). Re-derived.
- Gate-0 bias transfer to phi4: not transferable (the restated rows show
  face-specific implicit biases; the ruling's F3 catches this).
- Mistral PASS vs the wheel-overwrite defect: independent (candidate arm on the
  wheel under test; 87.2 is a frozen-anchor line; flag-off mistral on the
  candidate wheel reproduces the banked key bit-exact).
- Doer gate lines: ruff check python/ harness/ = 816 errors (matches the doer's
  "816 pre-existing"); ruff format --check = 12 files would be reformatted
  (matches "12 pre-existing unformatted"). Targeted tests: cannot run on this
  host (no wheel); the doer's test_qmv_wide results are cannot-tell from this
  run.
- Scrub 14f98032 vs pre-scrub 378103c8: content-only scrub of the r453c
  evidence files + regenerated manifest; pre-scrub raw retained at 378103c8.
  The pairing holds.

## REFUTED BY EXAMPLE

None. No necessity, possibility, or ceiling claim in the ruling is disproved by
an exemplar this run.

## THE GAP

- The exact implicit bias values in F3 (phi4 0.2688, mistral 0.3009 ms/token):
  no original board decode-ms banked for re-derivation (cannot-tell; the core
  F3 claim holds regardless).
- The box-venv wheel state (A5 leg): /var/tmp/r453c-4645 not reachable from
  this host (cannot-tell; the void stands on wheel_md5 + the doer's flag).
- The doer's targeted-test results (test_qmv_wide maxdiffs): not re-runnable on
  this host (cannot-tell).
- The flag-ON mistral config vs the board wheel: the board wheel is
  overwritten; only the flag-off cross-wheel identity is verifiable (cannot-tell,
  non-load-bearing).

## CHEAPEST NEXT TEST

Settle the biggest open item (is the packed-read config deterministic and
stream-exact, so the gate-1 HELD is unaffected and finding 2 stays a surface
note): read the three gate-2 phi4 candidate per-pair result files
(evidence/p13-1218/r453c-round2/gate2/phi4-mini/pair{0,1,2}-candidate/*.json)
and check identity_8token.logits_sha256 == `84b883eeb913...` in all three and
stream_sha == `adc48af7fc0a03dc`. Expected: all three identical + banked stream
-> the packed config is deterministic and stream-exact; finding 2 remains a
surface note for the operator, no gate failure. If the digests differ across
pairs -> the packed config is non-deterministic at float level; escalate as a
new finding against the gate-1 HELD. (The gate2 session log already shows all
three candidate arms at `84b883eeb913...` with the banked stream; the per-pair
JSONs are the canonical confirmation.)

## GATES (this run's worktree, record branch 99f0c229)

- ruff check python/ harness/: 816 errors (matches the doer's pre-existing count).
- ruff format --check python/ harness/: 12 files would be reformatted (matches
  the doer's pre-existing count).
- targeted tests: cannot run on this host (no wheel); the doer's claim is
  cannot-tell from this run.
