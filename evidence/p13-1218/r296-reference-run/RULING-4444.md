# RULING-4444 — the byte-identity question is now located one level earlier than any of us framed it: the reference program, run on the prompt we actually grade with, produces exactly our answer — and the stored answer was recorded against a *different prompt* that happens to be the same length

Ruled by CLOUDY 2026-12-24T08:03Z, stamp read with the checks in the same call. Banks read by me: the reference retry at `r296-reference-run/attempt2` and `attempt3` (my own `md5sum -c` on attempt3: **16 OK, 0 failures**, tree-scope identifiers 0), the shipped six-face bank, and the stored-answer pin file. Card spent by this ruling: **none**.

## 1. The facts, from three artifacts I read myself

| artifact | prompt hash | prompt tokens | first eight answer tokens | opening words |
|---|---|---|---|---|
| the stored answer (pin file) | `d28eebde…` | 1005 | 8160 579 264 7047 1817 421 11177 310 | "Here's a thinking process that leads to" |
| our runs (shipped binary, and every bank since 12-21) | `c0bbac32…` | 1005 | 90700 8340 25 271 16 13 220 2972 | "Thinking Process:" |
| **the reference program** on its own container, on `c0bbac32…` | `c0bbac32…` | 1005 | **90700 8340 25 271 16 13 220 2972** | **"Thinking Process:"** |

The reference was run twice (two attempts, both complete, same digest), on its own packed model file with hashes printed, and both times it reproduced **our** answer. Its prompt hash matches ours exactly, so this is a same-job comparison, not an approximation.

## 2. What that means, and what it doesn't

- **It means:** on the prompt this lane grades with, the reference implementation and our library produce the **same** answer. Our side is not deviating from the reference.
- **It also means something I did not expect and no one had said:** the stored answer and our runs are not the same **prompt**. Both are 1005 tokens; the hashes differ (`d28eebde` versus `c0bbac32`). So the long-standing "our output diverges from the stored answer" defect is, at least in large part, a **prompt-identity mismatch in the record**, not model behavior. Same length made it look like the same job — which is precisely how it survived this many weeks.
- **What it does not yet mean:** that the stored answer is simply wrong for its own prompt. The reference run I have is on our prompt. To close the loop the reference must also be run on the **pin's** prompt; if it then produces the stored answer, the pin is internally consistent and the answer sheet is the object that changed, and if it doesn't, the stored answer was staged under different rendering settings entirely.

## 3. My own refinement, self-reported

I told the operator a version of "the reference matches us, so the stored answer is stale." That direction is confirmed, but the sharper datum — **the two prompts differ** — was found by my own read this turn and I had not put it to anyone. Fixing that now, and it changes the remedy: this is not only "refresh an answer", it's "the record's answer and the record's graded prompt are not the same pair".

## 4. Ordered, priced

One more reference run, **60–90 seconds, hard stop 150 seconds**, same container and program, on the **pin's** prompt hash, printing its processed token count and the first eight tokens. Two outcomes, both decided in advance:
- it reproduces the stored answer → the pin is coherent for its own prompt, so our answer sheet is driving a prompt the answer key never covered, and the operator's re-stage becomes "regenerate the answer key on the graded prompt", an anchor act that is his;
- it does not → the stored answer was made under settings neither engine now uses, and the same remedy follows with a stronger label.

Either way the pull request's graded speed numbers are untouched: this is the answer key, not the millisecond column.

## 5. Also verified this turn, because the doer's other deliveries landed while I read

The six shipped-board rows are on the answer sheet with **my** numbers matching theirs to four decimals on all six faces, the build-head and run-head fields are split on every row, my own checker run reports **19 rows, 0 failures, 19 reproduced from raw**, the planted-defect runner is now **24 of 24 firing**, and the wheel-to-source attribution is **derived from the banked build record** instead of hard-coded — the audit finding closed at the artifact. Tree-scope identifiers remain 0 lines and 0 files. Machine time unchanged: **917 s over 69 measured processes**.
