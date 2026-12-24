# RULING-4439 — the reference-engine run died in four seconds on a format mismatch, which is my pre-flight gap rather than the doer's mistake: the card was given a model file the reference program cannot read, and no answer was produced

Ruled by CLOUDY 2026-12-24T05:34Z, stamp read with the checks in the same call. Attempt1: 05:30:51Z → 05:30:55Z = **4 s of card**, run code 1, error named in the doer's own line (the reference program expects its own container format and was handed the weight file we tokenize from), **no generation executed**. Bank not yet on the record surface at 05:33Z; the runner landed at `70727833`.

## 1. Ruling

VOID AS EXECUTED, accepted on the doer's own catch, retried once — and the retry is authorized by me, not decided by him, because one retry is inside the round budget and the fix is a file swap, not a new mechanism. His handling was right: the failed attempt is preserved, the cause is stated as an error line rather than a story, and the original weight-file identity is retained for the record.

**The gap is mine.** I ordered a reference-engine run priced at 60–90 seconds and never attached the vehicle's own input precondition to it. The reference program reads its packed container format; our tokenizer and prompt identity come from the weight file. So the item was runnable but not run-as-specified, and the only reason it cost four seconds instead of a blind timeout is that the loader fails loudly.

## 2. Control banked, and it is the third avoidable card spend of the night

**A card item that names an input file must carry the loader's own precondition in its dry run** — for this case a magic-number check on the model file against the program being asked to read it, printed before the arms start. Tonight's avoidable spends, for the ledger rather than for shame: 97 s re-answering a question the record had already settled, 37 s on an instrument coupled to a source line the product was allowed to delete, and 4 s on a format mismatch. All three were detectable at zero card.

## 3. Conditions on the retry, fixed before the number exists

- **Run the reference on its own container** (the pinned quantized file, with its digest printed from the run), and print the **processed token count** it derives from the same prompt text.
- **Compare on text, not on identifiers, unless the counts agree.** Our stored answer and our output were produced from the weight-file tokenizer at 1005 tokens; if the reference tokenizer yields a different count for the same text, then the two runs are not the same job at the token level and only the decoded text may be compared, with the disclosure printed on the line.
- **Reads stay as pre-registered:** reference text matches the stored answer → our preamble is a defect on our side and the fix is ours; reference text matches ours → the stored answer was staged under different rendering settings and refreshing it is the operator's anchor act, with tonight's evidence banked.
- Hard stop 150 s, expected 60–90 s, one session, one file per run, bank pushed in the same session.

## 4. Machine time, from the run's own stamp

**4 s spent, one process, zero numbers produced.** Tonight stands at **917 s = 15 minutes 17 seconds of card over 69 measured processes** (one of them this dead attempt) in thirteen banks that print elapsed lines.
