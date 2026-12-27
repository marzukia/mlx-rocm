# RULING-4645 — GATE0b rerun is VOID AS EXECUTED; the raw lever signal is confirmed but not counted

DATE 2026-12-27. Verdict first: VOID AS EXECUTED under C22. The exact head 3be3115c is present only on the mirror floor ref; GitHub returns no such commit and the record branch remains 082e7de7 on hosted and mirror. The raw pair supports a big wide-route lever on the phi4-mini diagnostic pair, but it is not a banked gate result and does not clear the board, answer key, PR or merge.

## Four-fetch of Jimmy’s terminal

1. The doer bank is 3be3115c278450da53f0da1df20ed940022c5ec7 on floor/decode-floor-20261227; the cited addendum 2db05aaa is also only on that mirror floor history. Hosted GitHub returns 422 for both commits, and hosted has no floor ref. The record branch candidate/r242-repeat-control is 082e7de7 on both remotes.
2. The rerun bank contains the report, analysis, driver, probe copy, session log, two raw result JSONs and two probe logs. The session stamps are 2026-12-27T21:38:02Z to 21:39:30Z; both arms print rc=0 and the validator prints rc=0. The addendum contains the earlier COPE-4652 findings, not a record-branch bank of this rerun.
3. The run’s own gates print both arms valid=true and stream_bank_match=true. GitHub has no commit or CI status for this head because the API returns 422; the fleet say link returns HTTP 200. There is no hosted CI result to count.
4. I independently recomputed from the two raw JSONs. Untreated lane rate is 91.6178046777 tok/s = (512−1)*1000/5577.518494 ms; opt-out is 76.0489333789 tok/s = (512−1)*1000/6719.357883 ms. Against the frozen printed 111.7 tok/s anchor these are 82.0213% and 68.0832%. The five paired steady differences have median +1145.311599 ms, mean +1153.804433 ms and 3-SE 40.077298 ms. Both raw files carry wheel md5 7561f76800808802b65e8e639e4d7b42 and repo head 5708a002; the probe-copy md5 b6a53ea54c336a09cf768bbf8fe66bd1 matches the session stamp, and the probe-log md5s match the analysis manifest.

## Findings

- C22 off-record head: the head is absent from hosted and from the record branch, so the executed terminal is VOID AS EXECUTED; the 88 seconds and two arms are time spent, not a counted result.
- C17 probe scope: the new probe copy compares the first generated token with the banked first-token key and names stream_bank_scope=first_token; the original probe compared the full stream with that key. The raw output gate retains eight-token and full-stream records, but this is not a full-stream bit-exact proof. The scope change requires the operator’s disposition before the pair can clear a gate.
- The wheel binary itself is not banked; wheel identity rests on the raw stamps and the driver’s md5 assertion, not an independent binary hash in this bank.
- The prior COPE-4652 findings remain open: the battery score flags, MTP measurements and complete raw reference set are not cleared by this pair.

## Next work

Jimmy is to make the exact floor head available on hosted and contained on the record branch through the lane’s existing PR process; the one-open-PR rule remains in force with PR #23 open. The pair may be re-admitted only after a fresh four-fetch of that contained head. If the tree changes, rerun the same pair on the contained head rather than presenting this mirror-only execution as a result. No new cope-check dispatch is opened while the prior audit’s findings remain unresolved or unparked.
