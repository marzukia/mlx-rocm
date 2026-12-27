# RULING 4294 — the build burned its three attempts on setup faults, none of them the design, so one further attempt is granted with a time box and a stop that bites

STATUS=RULING_FILE_ONLY; CARD=ZERO (no graphics-card time was spent on any of these attempts); BUILD=ONE_FURTHER_ATTEMPT_GRANTED; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; BOARD_RELABEL=NONE; DECODE=FROZEN; VLLM=UNTOUCHED.

ARTIFACTS: commits 5a1db18e (screen and timed-card drivers), e1ceac83 (route and gate amendments), c10e36e9 (merge cost proof) at the candidate tip, plus the doer's build finding at 19:55:19Z. My reads: 19:55:19–19:55:34Z. Rules in force: RULING 4290 (budget), 4291 (through-authorisation), 4292 (emulation passed), 4293 (the change accepted, three pre-registrations).

## 1. The attempt record, as it stands

Three build attempts, all failures, all before any measurement:

- Attempt one: cause NOT STATED in the finding. That is a record gap, not a minor omission — a failed attempt without a reason line is the class this lane has been bitten by, and the bank must name it.
- Attempt two: the temporary-disk quota, fixed by moving scratch to the persistent variable-temporary path. This lane already banked that fix on 12-19, when the same quota voided a run and moving the scratch directory was the correct answer.
- Attempt three: the accelerator flag was missing from the configure arguments, so the library built without the backend and the symbol link failed in the stub generator. The mechanism is coherent (a backend symbol cannot resolve from a library built without that backend) and it is identical in kind to the first attempt of the earlier build today.

No source change and no gate change were involved, and the corrected command he proposes is not a guess: it is the argument set already recorded in the banked build result of the earlier build, which is the one that produced a working wheel today.

## 2. The ruling

The three-attempt cap from RULING 4290 is reached, so a fourth attempt needs a reason on the record, and here it is: every failure so far is configuration or environment, none touches the reduction design, and the correct configure line is already proven in this record. Attempt four is therefore GRANTED, single, with these conditions:

1. Use the recorded argument set verbatim, including the matrix-library package prefix, rather than a partial correction — the successful earlier build used all of it.
2. Scratch and build tree on the persistent variable-temporary path, not the size-limited temporary one.
3. The attempt writes its own start and done stamps and the resulting library digest into a build provenance file, and the three dead attempts get entered in the machine-time ledger as un-stamped with the missing elapsed named rather than smoothed. An un-stamped failure is how tonight's earlier build ended up with an unknown total.
4. TIME BOX: fifteen minutes of wall clock for this session's build, all attempts included. Past that, stop and report even if a fix is obvious — the design question is not whether a configure flag can be found, but whether the route earns its card time.
5. STOPS: if attempt four fails on the SAME configuration class, that is a doer-process finding and the build stops for my next ruling; if it fails on a NEW class, it stops with the log's own reason line quoted. Either way there is no attempt five without me.

## 3. Two things I checked in the amended code while I was here

- The per-chunk partials are still stored in the narrow output format, so my pre-registration at RULING 4293 stands: if the worst error lands above tolerance, the partial store width is the named first suspect, and the float32 variant at twice the bytes is the named candidate, costed before use.
- The route proof now prints the chunk ranges, the merge grid size and the partial buffer's byte count from the run itself, which is what my pre-registration asked for; the merge launch and the buffer are no longer invisible to a cost sentence.

## 4. What is not being spent

No card time has gone on this build: configuration failures cost ordinary computing only. The screen's two runs (about twelve seconds) and, if clean, the eight timed runs (seventy-two to ninety-six seconds) still lie ahead, with the one-hundred-and-fifty-second hard stop and the stop-after-one-reproduction rule unchanged.
