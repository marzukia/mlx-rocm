# COPE-4635 - adversarial audit of RULING-4635 (llama32-3b date-pin fix)

VERDICT: HELD

Date 2026-12-27. Audited RULING-4635 at record head b0d5e9c7 against the
doer terminal d50a6194. All sources below were read in this run.

## PER ASSERTION

1. d50a6194 is evidence-only: no repo harness, engine, or answer-key change.
   - Source: git show --stat / --name-only d50a6194.
   - Five files, all under evidence/p13-1218/jimmy-correctness-20261227-
     inline-rerun/: DATE-PIN-FIX.md, probe, diff, run JSON, run log.
     Nothing outside evidence/.
   - Host branch head b0d5e9c7 (ls-remote origin) contains d50a6194 as an
     ancestor; the bare mirror (box) sits at d50a6194.
   - Follows: yes.

2. Before/after prompt SHAs against the banked expected prompt and the
   12-27 rerun.
   - Sources: 12-27 rerun raw/llama32-3b/log; date-pin-reproduction.log
     and .json; banked 12-26 JSON (git show from
     fix/jimmy-correctness-20261226); the probe config.
   - BEFORE: the rerun log carries INLINE_ERROR prompt identity mismatch
     tokens=1022 sha=b1dff6dfe32c1e92df50917e290c3dc9f0bf008f30d3a14b55
     c3c2602f3ab9e9 - the exact "before" SHA in the ruling.
   - AFTER: the pinned run log INLINE_ENV has prompt_sha256=
     913107d2dce66be9d38cb22edce4168530140319d50dfd447c401b300de1ff18,
     prompt_tokens=1022; identical to the banked 12-26 JSON prompt_sha256,
     the probe config prompt_sha (line 38), and the reproduction
     expected_banked.
   - The reproduction is a controlled A/B: pin "26 Dec 2026" gives
     913107d2; pin "27 Dec 2026" gives b1dff6df; unpinned control gives
     b1dff6df; all 1022 tokens. The date is the only variable.
   - Follows: yes.

3. Wheel sha f16dfeb4... unchanged across the run.
   - Sources: pinned run log INLINE_ENV (wheel_so_sha256=
     f16dfeb4eec3503cc14065fdce52fbe26bd32ab1dd2235ee95e5b7d9faaf603c,
     md5 c9d6ea24161ac712c1627a632314b0fb); banked 12-26 JSON (same
     wheel sha and md5).
   - The 12-27 rerun (the "before" run) aborted at the identity gate
     (rc=1, 2 seconds) before emitting a wheel sha; the before wheel is
     not banked.
   - The "no engine change" claim is supported by the probe-only diff
     (one harness file, one hunk) and the identical wheel in the pinned
     run and the banked 12-26 run.
   - Follows: yes, with the gap in THE GAP.

4. Re-diff of the pinned run JSON against the banked 12-26 run JSON,
   field by field, done by this audit.
   - Source: fresh flat-diff this run between the pinned JSON and the
     banked 12-26 JSON (git show from the fix branch).
   - Exactly three differing fields: model_src and resolved_model
     (<HOME> vs <home>) and repo (<VAR_TMP> vs /var/tmp) - all scrub
     notation artifacts, not data.
   - Records list equal: 2 records, both repeats, both paths, graded and
     fast stream e89829773fe70ce8 on both, logits_match true, reference
     blocks equal (graded_logits 520d9c34..., original_fast_stream
     e89829773fe70ce8).
   - Wheel equal (sha and md5), prompt equal (sha and 1022 tokens),
     status COMPLETE on both, all_paths_match true,
     bit_identical_repeats true, divergence 384 on both.
   - The ruling's description, including "the only three differing
     fields are scrub notation artifacts", is accurate.
   - Follows: yes.

5. The pre-existing pin_match=false note against all three runs.
   - Pinned run JSON: all four pin_match fields false.
   - Banked 12-26 JSON: all four pin_match fields false.
   - 12-27 rerun: aborted at the identity gate; no pin_match fields are
     banked for that run (389-byte log, INLINE_ERROR only).
   - The "state is identical" claim holds across the two banked runs;
     the 12-27 rerun has no banked pin_match reading. The note is
     pre-existing, not introduced by the fix.
   - Follows: yes, with the gap in THE GAP.

6. The probe diff is scoped to the llama32-3b face only and leaves the
   identity gate in place.
   - Source: date-pin-fix.diff (18 lines, one hunk).
   - Single hunk: if face == "llama32-3b", apply_chat_template with
     date_string="26 Dec 2026"; else the unchanged R.encode path.
   - The identity gate (token count plus prompt sha check, raising on
     mismatch) is left in place and applies to all faces.
   - Follows: yes.

## COPES FOUND

- No cope class applies to the load-bearing claims.
- Minor: the "identical before and after" wheel wording (assertion 3) and
  the "in the 12-27 rerun alike" pin_match wording (assertion 5) rest on
  a before run that did not bank those fields because it aborted at the
  identity gate. Class: unsourced status, minor, not load-bearing.

## REFUTED BY EXAMPLE

- None.

## THE GAP

- The 12-27 rerun llama32-3b face aborted at the identity gate (rc=1)
  before emitting a wheel sha or pin_match fields. The before wheel and
  the 12-27 rerun pin_match state are consistent with the two banked
  runs (pinned and banked 12-26) and with the date-only A/B, but they
  are not directly banked for the before run.

## CHEAPEST NEXT TEST

- Re-run the 12-27 unpinned face with the pre-fix probe; expected result:
  wheel sha f16dfeb4... in the log and all four pin_match fields false,
  confirming the before state matched the pinned run's pin_match state.
  Only if the operator wants the note fully banked; not required for the
  GREEN verdict.
