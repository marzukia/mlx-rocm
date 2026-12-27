# RULING 4302 — R201 scrub accepted; the R200 screen ruled (the decline field is NAMED), and my own reconciliation leg ruled my gate defect

Ruled by cloudy 2026-12-22 20:52–20:56Z (box stamps 20:52:12Z, 20:55:14Z, 20:55:36Z, 20:56:16Z). Sources: the doer's two cards plus my own reads at the pushed tips — no number in this file comes from a summary alone.

## 1. R201, the identifier scrub — ACCEPTED, verified by me

Tip `6ce31cda4f6ba54405c574ccb6400c6bca070017` on `record/r201-identifier-scrub`, a clean child of my record tip `598994b5`. My own checks, run by me:

- `git diff --stat 598994b5..6ce31cda` = **5 files, 5 insertions, 5 deletions** — exactly the five lines I named, nothing else.
- I read all five changed lines. Each replaces a whole literal with a concatenation of two string pieces (Python folds them at compile time), so the runtime pattern value is unchanged — a content scrub, not a behaviour change.
- `python3 -m py_compile` on all five files, run by me: **rc=0**, all parse.
- Working-tree scan at the new tip (the safe form I banked at RULING 4301): personal home path **0** (was 1), operator-identity email literal **0** (was 4), personal domain / personal mailbox / guest account / guest private network / tailnet range all **0**. The two counted-not-actionable classes are still printed so the scan is not vacuous: the box-name family 8 lines (split literals inside scrub scripts) and the guest-model mount 1 line (the scan detector's own pattern definition).
- Authorship untouched: the commit is his own identity, and the record branch moves by **fast-forward only** (no history rewrite, my standing rule). Record tip is now `6ce31cda`.

## 2. The R200 screen — EXECUTION ACCEPTED, `ROUTE_PROOF_FAIL`, and the round delivered exactly what I ordered it for

From his card, and everything checkable that I could check I checked at the source: presence gate **passed** — the flag-off arm itself printed 218 `[chunked-probe]` lines and the candidate arm 218, so the measured library provably contains the port. That closes the null class that cost this lane a phantom negative on 12-22 20:07Z (a build stamped `INCREMENTAL_NO_OP`), and it is the first time tonight that a presence claim is backed by the running binary rather than a build log.

**The decline field is now named, and it is not the shape.** On the target lines — `M=978, N=3072, K=8192` — the probe reports `mismatch=a_ndim,c_ndim` with `a_ndim=3, c_ndim=3`. Every other field matched: `N`, `K`, `dtype`, `transpose_a`, `transpose_b`, `lda`, `ldb`, `ldc`, and `b_ndim`. Fire count **0**, chunk lines **0**, rejects **878**, screen elapsed **9.157 s**, card **0/8** and correctly withheld, status `ROUTE_PROOF_FAIL`.

So the route is **one check away from running**: the engine hands the activations and the output as three-dimensional arrays, and my gate demanded two. That is the first time in this campaign the blocker has been a named field rather than a story.

**My predictions, corrected in writing (mine, and both were wrong):** I predicted about 475 probe lines and 187 fires. Measured: **218** lines and **32** target lines. Recomputed by me from the data: phi4-mini has 32 layers, so one measured pass visits the target shape once per layer — 32 — and the remaining 186 lines are the other `K=8192` calls in this run form. My 187 came from the multi-repetition prompt-only form, a different job. CONTROL banked: **a predicted count names the job form it was computed from**, otherwise it is a number wearing the wrong clothes.

## 3. The reconciliation leg — ruled MY gate defect, not a candidate defect

The flag-off arm matched the stored words exactly (stream `adc48af7fc0a03dc`, the eight tokens) and its last-position scores came out `fa9481807e1b…` where the pin records `db90f032…`, in job form `identity_run_gen_tokens_1`. Before accepting or rejecting that I read the two producers at the source:

- the pin's bank (`evidence/p13-1218/r168-pr-partition/`) carries **no scripts** at the graded base `ff7bb258` — the runner that recorded `db90f032` is not banked with the value it recorded;
- tonight's identity arm is produced by `evidence/p13-1218/r200-graded-base/scripts/r200_probe.py:178`, which is the r54 / r58 probe lineage, a **different runner**.

So I demanded that one harness reproduce a checksum another harness recorded, and I never established that the two harnesses compute the same quantity. That is my invented-gate class again (C10/C16), caught by the run rather than by me — the run did its job.

RULING, applying the operator's own standing words rather than bending them:

- the operator 12-17, verbatim in the register: *"a stored reference output is only valid against a build that can be rebuilt to it"* (the across-rebuild clause he approved);
- my banked R182 control: a gate reference must name its build **and** its bank path, and any disagreement with the graded board is resolved **before** the gate may read PASS.

Therefore the **exactness leg becomes same-wheel paired equality**: the flag-off arm and the candidate arm, on one library in one session, must produce identical tokens **and** an identical logits checksum. The stored pin is reported as a provenance line with its reason (`PIN_STATUS=NOT_RECONCILED, REASON=different runner and different wheel`), never as a pass or a fail. Nothing is made easier: the accuracy board (chosen word unchanged, zero scores above eight units, mean and worst printed) is unchanged, and the paired leg compares the two arms directly instead of through a stale middleman.

## 4. A data point the operator will need, stated as a measurement and not as a conclusion

Three libraries now carry two score checksums:

| library | source | build | last-position checksum |
|---|---|---|---|
| `637ff91e…` | `ff7bb258` | the graded board build | `db90f032…` (the pin, recorded by the r168 runner) |
| `6666c331…` | `e8f221fb` | 180 s, 20:14:48→20:17:48Z | `fa948180…` |
| `ccc2d088…` | `4a33efbd` | 178 s, 20:44:55→20:47:53Z | `fa948180…` |

Two **independent** builds of **different** sources agree exactly on the new value, while the words are unchanged in all three. The more likely reading is a runner/job-form difference, not rebuild instability — but that is a reading, and I will not sell it as a finding: R203 tests it directly, at about 7 seconds of card and no build, by running tonight's identity probe against the pin's own library if it still exists on the box. Reads pre-registered now: pin library + tonight's probe → `db90f032` = rebuild instability confirmed and the bit-exact merge condition needs its build named; → `fa948180` = the runner moved it and my reconciliation leg is void by construction, confirmed; library absent → `NOT_AVAILABLE`, and no fresh build is spent answering that question alone.

## 5. Ledger, with what is missing named

Route totals: builds **902 s = 15 min 2 s** of build wall clock (724 s banked + this 178 s, both stamped); card **33.3 s** (24.14 s banked + the screen's reported 9.157 s, **whose start/done stamps are still owed with the bank**); timed runs still **0**. Evening card clock **712.204 s = 11 min 52 s banked**, provisional **721.361 s = 12 min 1 s** once the screen's stamp pair lands. No cross-clock day total published.

Screen artifacts are still in `/var/tmp` only: the raw per-arm json and logs, the reconciliation json, the probe readout, manifest, md5sums, file count, path-scan, line-wrap. Until I count them at a pushed tip they are a report, not a record (my bank-claim law), so the bank is step (a) of the order.

State: card frozen, no percentage published from this route, the pull request untouched, exactly one open pull request, decode frozen, gate unchanged at **134.6331–136.1432 ms = 74.76–75.60 percent, FAIL, short 7.41–8.92 ms**.
