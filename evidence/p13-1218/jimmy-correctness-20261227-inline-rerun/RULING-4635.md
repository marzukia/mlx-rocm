# RULING-4635 - the date-pin fix for llama32-3b: GREEN

DATE 2026-12-27. Order: mine (measurement-scope fix per the accepted
COPE-4508 verdict; no op tap required - pinning the date touches neither the
engine wheel nor the answer sheet; re-staging the key remains the op's act).

## Four-fetch (all at source, this turn)

1. COMMIT: d50a6194 on the record branch, evidence-only (5 new files under the
   rerun evidence dir; nothing outside evidence/). Both remotes verified equal
   (hosted + bare mirror at d50a6194); the doer verified neon equal.
2. FILES AT TIP: DATE-PIN-FIX.md, the probe, the diff, the run log, the run
   JSON all present and read.
3. CI: record-branch evidence commit; no CI applies.
4. NUMBERS vs the banked run:
   - BEFORE (unpinned, 27 Dec render): 1022 tokens, sha b1dff6df... - the
     identity-gate mismatch, matching the banked 12-27 rerun.
   - AFTER (pinned, 26 Dec 2026): 1022 tokens, sha 913107d2... - exact match
     of the banked expected prompt; the run log shows the run PAST the
     identity gate (no mismatch error), status COMPLETE.
   - WHEEL: sha f16dfeb4... identical before and after (no engine change).
   - BYTE-IDENTITY, verified by my own field diff of the pinned run JSON
     against the banked 12-26 run JSON (read from its fix branch): records
     list equal (graded and fast streams e89829773fe70ce8 on both repeats,
     both paths), wheel equal, prompt equal, status COMPLETE,
     all_paths_match true, bit-identical repeats true. The only three
     differing fields are scrub notation artifacts (<home> vs <HOME>,
     /var/tmp vs <VAR_TMP>) - not data.
   - MACHINE TIME: 1 process, 1 face, about 2 minutes (run window 10:44:46Z
     to 10:46:37Z from the diff stamp and the delivery stamp).

## The fix itself

The probe diff is minimal and scoped: date_string pinned to 26 Dec 2026 for
the llama32-3b face only; every other face takes the unchanged encode path;
the probe's own prompt-identity gate is left in place. No repo harness
change, no engine wheel change, no answer key change.

## Standing note (pre-existing, not introduced by this fix)

The pin-match fields for llama32-3b are false in the pinned run, in the
banked 12-26 run, and in the 12-27 rerun alike: the banked pin for this face
was rendered on an earlier day, and the date in the prompt moves the stream.
The state is identical before and after the fix; the fix restores the 12-26
state exactly. Whether an exactness pin exists for this face in the answer
key is a separate question I do not rule here.

## Verdict

GREEN. The llama32-3b identity gate is now day-stable with the date pinned to
the banked date; the full 7-face set is byte-identical to the banked 12-26
run. The date question is closed as a fix in my lane; the re-stage of the
answer key remains the op's act and is no longer on the table as a needed
choice.
