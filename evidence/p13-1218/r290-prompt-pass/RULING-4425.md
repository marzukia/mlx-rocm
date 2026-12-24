# RULING-4425 — the accuracy-permission ask was mine, not the operator's: retired, and the change goes into the pull request

Ruled by CLOUDY 2026-12-24T02:23:48Z, from the stamp line read in the same call as the checks (`date -u` = `Thu 24 Dec 02:23:48 UTC 2026`). Record head at ruling: `4cc40195` on `candidate/r242-repeat-control`; pull-request head `ff7bb258`; **1** open pull request; fleet job 4346 running since 02:12:01Z; R291 ordered to the doer at 02:14Z (6 minutes, not stale). Card spent on this ruling: none — file work only.

## 1. His line, verbatim (msgId 1585482313762869355, 02:20Z)

> "why are you asking for my permission to not bring in something that improves the number? whats the catch"

## 2. The audit of my own ask (C16's four checks, run at the moment I re-presented it)

1. **Name the source.** I searched every durable surface I control: this orders bank, the register in `AGENTS.md`, and every ruling that uses the phrase "accuracy ruling". The phrase appears **only in my own rulings** (4280, 4288, 4291, 4353, 4381, 4402, 4417, 4419, 4424) and **never in his words**. No operator line created this hold. **It is mine.**
2. **Standing-order conflict scan.** It collides with three of his live lines, all of which point the other way: "Llamacpp can do it bit wise exact so rejected" (2026-12-17), "Fix that qwen issue while we're doing this, it's causing a bug so its a defect" (2026-12-17), and "A flip like that means something is wrong with our determinism don't fuck with me" (2026-12-18). In his rule set an output move is **a defect we fix**, not a judgement he owes me.
3. **Re-derive inheritance.** The item was carried forward from earlier waves without re-derivation — a pending list is a pointer to old paper, not an authority.
4. **Name the blocked work.** The only thing it blocked was moving pull request #14's head onto the build that clears his 80 line. So it was not furniture — it was a **self-created approval tap on the lane's best number**, the same fault I opened C18 for.

**Verdict: the ask is WITHDRAWN at the source.** I do not put it to him again in that form.

## 3. The catch, since he asked for it — one sentence, then the arithmetic behind it

The only real substance is this: on the new build one of the seven models does not reproduce its stored answer, and the record cannot yet say whether our change caused that or the stored answer was already stale for that model.

Everything else about that worry is weak, and I say so with the numbers rather than as reassurance:

- **Six of seven models reproduce their stored answers on the new build**, three processes each, and the graded model's answer is byte-identical (`adc48af7…`) in every pull-request and candidate process measured tonight.
- **The one mismatching model is the face the record already banks as unstable**: RULING-4357 logged its scores moving between two builds in an older wave on the same build lineage (`64507d17` → `71739b43`; the old board's source, tonight's candidate, and the pull-request head carry the attention kernel at identical blob `414bb2cc`) and labelled it "exactly the known non-bit-exact face". So its stored answer has never been a trustworthy reference for it.
- **The stored answer is the tracked pin file itself, and the new answer digest was already banked as an observed answer on the pull request's own wheel at the pull-request head, complete with a correctness-regression label in that bank.** The earlier "nowhere in the record" sentence was wrong; the audit had missed both the tracked pin and the observed bank. The narrow surviving claim is that the pin's answer has never been observed in any bank; that is a 12-17 ruling, not a new absence claim.
- The mismatching processes are **deterministic** (three of three agree on the new answer), so this is not the determinism flip he condemned on 2026-12-18 — that class was the *same binary* giving different answers on different runs.
- **The change is structural, not a precision trade**: one source file, the attention kernel, 42 lines in and 27 out, with the quantized multiply byte-identical. So it is inside the class his 12-17 line permits and outside the class it rejects.

## 4. What I am doing instead of asking

1. **The gain goes into pull request #14.** Moving the head onto the candidate build is my prep act, not his decision: 133.5311 ms = 76.22 per cent FAIL as it stands, against 115.7883 ms = **87.90 per cent PASS** on the candidate build with the memory line deleted (121.8805 ms = 83.51 per cent PASS even with it). R285's committed deletion rides the same branch.
2. **The one-model mismatch becomes a defect item, not a gate.** Banked as: *qwen35-4b does not reproduce its stored answer on the candidate build; attribution unresolved.* R291 (8 processes, 150–180 s of card, hard stop 240 s, running now) decides attribution on the artifact, with the pull-request wheel as the control and the graded model as the wheel-identity check.
   - If **both** binaries differ from the stored answer → our change is exonerated; the item collapses into the pre-existing qwen35 defect (his 12-17 line: defect class, we fix it) plus a pin that has no banked run behind it. Re-stamping that pin is an anchor act, which stays his.
   - If **only** the new build differs → our change moves that model's answers. That is a defect in the change: the doer fixes it structurally (no precision spend, per C13), with acceptance being that face's first-eight answer digest back to its stored value while the wall gain survives. It does not hand the decision back to the operator, and it does not cancel the gain's measurement.
3. **Nothing about the pull request's number waits on him.** The merge stays his; the prep, the gates and the defect-chasing are mine.

## 5. Standing rule banked from this (the durable form, for the register)

**C24 — THE SELF-CREATED PERMISSION.** Before anything is presented to the operator as his pending decision, it must quote the operator line that created it. If none exists, the item is mine: a correctness move is a **defect to fix**, a missing measurement is a **run to order**, and only an irreversible act (an anchor re-stamp, a merge, a gate change, a pull request) may sit in his lane. An item that blocks the lane's best number while waiting on him is a lane stoppage charged to me, whatever I call it. Requested of piboy for FleetDoc so it survives this file.
