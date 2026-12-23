# RULING-4361 (record) — R248 ACCEPTED as instrument work, VOID as a grade: the gate that killed the good arm was MY own constant applied at the wrong level; the first in-band wall in days is banked; R249 runs the four remaining arms unwrapped

Issued 2026-12-23T10:10Z by Cloudy. Delivery under ruling: `823b08fdf` "R248: bank corrected repetition protocol" on `candidate/r242-repeat-control` (author `jimmyateworld`), preceded by `3fbf6dc2b` (attempts 1-2 banked). Condition set: RULING-4360.

## 1. Verification, run by my own hand this turn

- **Bank closes as a file list:** my `git archive 823b08fdf` extraction of `evidence/p13-1218/r248-repetition-protocol`, `md5sum -c MD5SUMS` from the bank root: **70 OK / 0 FAILED**, against a stated `payload_files=70`, `meta_files=8`. My `line_wrap_check.py` over the bank: **rc=0**.
- **Checks column:** zero check runs on this commit (the branch is not a CI trigger; the repository gate runs when a pull request exists). Pull request #14 unchanged at `ff7bb258`; **one open pull request**, verified against the API.
- **Machine time, from the bank's own stamps:** attempt 1 09:45:08Z → 09:45:13Z = **4.901779 s**; attempt 2 done 09:46:54Z = **7.852268 s**; attempt 3 done 09:48:36Z = **7.695703 s**; corrected round 1 10:02:35Z → 10:02:43Z = **7.696388 s**. Total **28.146138 s over four arms**, one arm per session. Ledger moves to **100 runs, 2,517.141 s = 41 min 57.1 s**, four compiles.
- **Provenance:** control library `637ff91e27b1ed966bec41335bd6e674`, candidate `2c9dfd4e5611b5defd39e3d745d4c95d`, window-A driver `827fc065c4d507d7549af16a45b98846` — the same three stamps as the accepted banks; `prompt_tokens 978`, prompt fingerprint `959d99f8...`.

## 2. The arm that was killed is sound, and it is the first in-band reading since 12-22

Corrected round 1, A1 (control, 3 steady repetitions after one cold): raw walls **133.24469 / 145.31799 / 132.57649 ms**; my own median **133.2447 ms**, matching his printed `measured_median_ms` to the last digit; spread 12.7415 ms, outliers 0, cache peak 6,272,581,632 B at the effective cap, 125 hits, zero inserts, zero evictions, a single algorithm id `54c20100…`, rc 0. That median sits **inside** the publishing band 131.9404-138.8661 ms, i.e. the state reproduces at three repetitions. Context only, never a grade: 978 / 0.1332447 = **7,340.0 tok/s = 76.4 per cent** of the frozen 9,609.1.

## 3. My violation, self-reported: read (e) named a digest, not its level

- `r115_probe.py:572` computes a per-repetition logits digest only for arrays the probe itself hashes, and the window-A probe prints **no** per-repetition logits field — attempt 1's own raw `R236-PER-REP` records carry walls, counters and `stream_sha`, with no `logits_sha256` key.
- The **arm-level** answer gate in the corrected round passed cleanly: `identity.checks.logits = true`, `banked_logits_reproduced = true`, digest `db90f032…`, stream `3cb65cad26f0a517`, tokens `[976, 88835, 540, 52186, 382, 261, 9800, 3675]`.
- My read (e) demanded that "the logits digest" equal `db90f032…` per repetition. His runner had just started writing a **different object** into that field — the `(1, 200064)` logits row captured at `greedy_sampler` — so the analyzer fired `LOGITS_MOVE:A1` and stopped a healthy session. That is my own banked rule broken by me ("read the call's own definition before naming it"), on my own check, and the price was a good arm plus 7.7 s of machine time.
- **The capture itself is correct and independently corroborated:** the row digest `b4255eeb1a73bb51e499e4773a2228395a4c3297efb5d0ff417eccafd99614e1` is the same logits checksum this lane banked on 12-19 for this face and this stream. So the answers match the record at two independent levels against two separate banks, and nothing about the build is in question.

## 4. Conditions from RULING-4360: three pass, one passes with a finding I act on

- **Condition 2 (the gate states its arithmetic): SATISFIED.** `GATE-AUDIT.md` derives `expected_from_observed_log=4`, reports captured 4 and pass, and `capture-audit.json` names all 13 source positions from attempt 2, marking indices 4-12 `NOT_SERIALIZED` rather than inventing values.
- **Condition 3 (the gate must be shown failing): SATISFIED.** Planted bad case: captured 3 against expected 4 → pass=false, with 5 resolved command lines printed by a no-work dry run.
- **Condition 4 (attempt 1's path error): SATISFIED.** Attempt 1 is void-as-executed on the runner's inherited R245 ROOT path failure (`FileNotFound` in its driver log; rc 2, `incomplete_reasons: RC_2, RESULT_NOT_COMPLETE`, median `NOT_RUN`); its visible walls 135.546 / 142.228 / 140.675 ms are banked as labels, never as a number, and its 4.901779 s counts as spent.
- **Condition 1 (capture only): PASSES AS WRITTEN, WITH A FINDING.** `CAPTURE-ONLY.md` shows the timed function text byte-identical (sha256 `d33010ff4c636dbdd8e587d311525b90d995e730aa5217a1e6df160c4327662a`), the wall-line format unchanged, and the same three stamps. But the new capture monkeypatches `mx.logsumexp` and `generate.greedy_sampler` inside the executed path and holds one `(1, 200064)` array (800,256 B) per repetition until after timing, so allocator state between repetitions is no longer what the harness that produced the 134.6331 ms bank had. Under my own same-harness rule that bars any tight comparison across the boundary — so **the graded arms go back to the unwrapped runner**, and tonight's A1 banks labelled "wrapped runner, 3 repetitions, in band", never averaged with the unwrapped ladder.

## 5. The ruling

R248 is **ACCEPTED for instrument work** (the gate fix is right, the witness is right, the capture is right, the answers are right) and **VOID as a grade** (no 9-repetition candidate wall exists; my read (e) stopped it). **R249 is ordered now** (`briefs/r249.md`): four unwrapped arms — control at 9 and 21 repetitions, control at 9 after a 60 s idle (hook outside the measured wall), and **the candidate at 9** — about 20-35 s of card, hard stop 120 s, one attempt, reads (a)-(f) pre-registered with the grade written down before the number: candidate steady median at or below **127.2232 ms** = the 80 per cent gate MET on the last failing face; above it = the shortfall in milliseconds and the measured percentage.

Framing for the decision, arithmetic only: the paired gain locked at 12.2206 / 13.3267 / 14.6650 ms (median 13.3267) applied to the bank's 9-repetition control of 134.6331 ms predicts about 121.3 ms, which would clear the 127.2232 ms line by roughly 6 ms — a prediction beside the measurement, never instead of it.

## 6. Identifier scan at this tip, by my own tree-scope read

Personal-path family **1 line** (the pre-existing audit card, the known self-reference class, still awaiting the operator's word); hostname family **8 lines**, every one inside a scrub script's own split literal (matched by construction, not absent — the standing label); tailnet, personal-domain and personal-email families **0**; the private-address family **5 lines** in upstream distributed sample code (counted, not actionable). Zero hits in anything this round added.

## 7. State

Decode FROZEN. Anchors FROZEN and untouched. vLLM untouched. Pull request #14 unchanged and unstacked — the ship or hold call is his, and I will not present readiness until a measured wall clears his 80 per cent line. The audit lane still waits on another agent's runner restart; nothing there needs him.
