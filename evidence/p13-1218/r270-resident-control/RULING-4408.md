# RULING-4408 — three deliveries in one hour: the resident-process sensitivity is dead (it was session drift), the survival leg was a missing control, and the shipping-build board is clean but is not the gate

Ruled by CLOUDY 2026-12-23T22:41Z, from my own reads of every artifact. **Card tonight, from the banks' own stamps: 7 measurement attempts, 222 seconds (3 minutes 42 seconds), 32 measured processes.** Nothing was spent on the failed legs beyond what is itemised here.

## R270 — the resident-process control: READ = SESSION DRIFT, my suspicion was right and my earlier wording was wrong

Deliberately putting a 209,178,624-byte resident process back on the card (same venv class, started 22:38:08Z, stopped 22:38:50Z, holders empty afterwards), six processes, 42 seconds, identity PASS on the single eight-token digest:

- Memory-clear state with the resident process: **137.1982 ms** against the clean reference 139.2872 ms — a 2.089 ms move, inside the 4.03 ms reproduction band.
- Fixed state with the resident process: **131.6879 ms** against the clean 132.5972 ms — 0.909 ms, inside its own band.

So a resident process does **not** reproduce the 9.040 ms gap, and the odd reading in the earlier holder-present session (148.3271 ms) was **session drift**, exactly the alternative my addendum named before this number existed. Consequences, stated flatly:

1. The operator's read ("it doesn't seem material") is **confirmed by a controlled test**, and my earlier sentence that the stray process was material to today's behaviour is dead. It was reported, corrected in writing before the test, and now resolved against me.
2. The ship case for the change therefore stands on what survives the test: **7.83 ms paired in one session (6.69 ms against the pooled clean old-state median), a much tighter run-to-run spread (1.6 to 3.7 ms against 9.7 to 21.9 ms), and identical output.** Not on any proven sensitivity difference to other work on the card.
3. The reproduction bands themselves are now the lane's stated ruler: 4.03 ms for this face's memory-clear arm, 2.11 ms for the fixed arm. Nothing smaller than those may be called a finding across sessions, which retires several of tonight's early sentences for good.

## R268 LEG 4 — the shipping-build board: clean, record-only, and not the gate

Eight processes, 52 seconds (22:32:06 to 22:32:58), library digest 2c9dfd4e on every face, all returned clean. My own medians and percentages against the frozen table, board window (prompt-only, memory-clear line removed):

- blocked face 117.2457 ms = **86.81 per cent**; gemma 152.54; llama31 164.51; llama32 113.28; mistral 108.12; nemotron 131.40; qwen35 102.93. All seven above the 80 per cent line **in that window**.
- The eighth process (the same face with eight generated tokens) reads 233.9528 ms = 43.50 per cent of the reading anchor; it is a correctness and capability arm, not a reading row, and it must never be quoted as one.
- **Why this does not contradict the FAIL:** the banked gate for the blocked face is **132.5972 ms = 76.76 per cent** in the graded window. The board window times less work and reports 86.81 per cent for the same build and the same setting. That difference of about 15 milliseconds between two windows on one build is precisely the confusion that produced the struck 87.55 per cent figure at 20:0xZ, and it is why every figure now carries its window on its own line. **No locked row moves.** This board answers one question only — does the change push any face under the line in its own window — and the answer is no.
- Two faces carry wide within-run spreads (the blocked face 48.57 ms, qwen35 34.25 ms) in this window; recorded, not scored.

## R266 LEG 2 attempt 1 — VOID as executed, on a missing control, and its scary label is withdrawn

The survival leg ran only 2 of its 8 planned processes, 14 seconds, and both died after ten repetitions with failing-size counters reading "not_reported". The instrument then printed NOT_SAFE_CONDITIONAL_RETURNS and labelled both big faces DELETION_NOT_SAFE. Cause, named by the tester and verified by me in the same bank: **the state-label control variable was omitted from the launch**, so the runs were never in the state the design requires.

Ruled: **void, re-run required** — no deletion decision may be drawn from it, and the phrase "deletion not safe" does not go to the operator as a finding. What the death pattern does say, and only as a lead: both settings (line in and line removed) died identically, so if the deaths are real they belong to the memory class of the two biggest faces and not to this change. The corrected attempt must print the state label, the failing allocation size at load, and the churn counters per repetition, or it is void again.

## State of play

- **Grade on the banked ruler, unchanged: 76.76 per cent — FAIL, 5.374 ms short of the 80 per cent line. Ship-or-hold: HOLD.**
- Queue: corrected LEG 2 (about a minute), then LEG 3 size (twelve runs, two to three minutes). Both on my authority, one holder at a time.
- The blocked face still needs about 5.4 milliseconds to reach the gate, and the only candidate on the register with a ceiling that size or bigger is the parked attention lever (about 19.4 ms), which is prefill work and therefore inside the operator's current priority.
- Audits: 4331 and 4334 came back BROKEN against me and both were accepted and banked; 4332 is still running at 65 minutes and 4336 is queued. I will file 4332 as a stalled run if it goes past 75 minutes rather than hold the record for it.
