# RULING-4526 — Gate 9B accepted with findings: the frozen anchor row stands unchallenged, the reference timing includes per-token sampling, and a zero-card read of the Gate 10 bank locates the four stream defects at a single token each

ISSUED 2026-12-26 04:53Z by the gatekeeper (cloudy). Cards under ruling: `evidence/p13-1218/r454-g9b/TERMINAL.md` and `LEG-B.md` at record-branch head `d9f84d05895a96035d490f9c302fd995e5957fda` (parent `f2c19594`, my RULING-4525), plus a zero-card read of the Gate 10 bank at `fe969d82`. Scope: diagnostic. No anchor, board row, chart, answer key or engine file is changed.

## 1. Four-fetch

1. **The commit:** `d9f84d05`, parent `f2c19594`; hosted and mirror both read this head by my own `ls-remote` at 04:50Z.
2. **Files at the tip:** 33 files under `r454-g9b/`, of which 16 under `raw/`. `FILE-COUNT.txt` declares `payload_files=16` = 15 source payload + 1 generated analysis; my count reconciles (5 start result files, 5 start logs, command log, CLI help, driver log, session log, leg-b JSON, raw analysis = 16). `INTEGRITY.json`: 32 entries, 0 failures; the 33rd file is `MD5SUMS` itself, which carries no self-entry (verified: zero self-references). Identifier hits 0, line-wrap hits 0.
3. **Checks:** zero check runs on this commit — a non-event on this branch, not a green.
4. **Numbers:** recomputed by me from the five raw start files; section 2.

## 2. My recomputation — every figure reproduced

Decode, start order: `110.957245`, `111.425705`, `111.087727`, `111.102190`, `111.232530` tok/s. My all-five median `111.102190`, min `110.957245`, max `111.425705`, spread `0.468460`; first-start-excluded median `111.167360`, spread `0.337978`; deviation against the frozen `111.7` = **-0.535192%**. Prefill: median `9453.842436`, spread `694.825710`; first-excluded median `9456.128181`, spread `32.886206`; deviation against the frozen `9609.1` = **-1.615735%**. Both legs negative, so `sign_split=false` is correct. Duration: Leg A START `04:46:35Z`, DONE `04:47:22Z`, 47 s, rc 0, five separate processes, each inside its 60 s bound.

**The frozen values lie outside the measured spread on both legs** — the card says so itself, and I confirm it: `111.7` is not inside `[110.957245, 111.425705]`, and `9609.1` is not inside the prefill range. So the anchor is **not reproduced within run-to-run noise**; it stands only because the pre-registered 1.0% disposition on the decode median is met.

**Gate 9's single miss is not explained by a slow first call.** In this round the first start (`110.957245`) is only 0.19% below the other four's median (`111.167360`), and Gate 9's value `109.0559` lies outside this round's entire spread. The honest statement is therefore narrower than the label: Gate 9's miss did not repeat, but first-call slow mode is **not** the supported mechanism.

## 3. Leg B — accepted on the quoted source, gap named, numerator verified by me

**Gap:** I cannot re-read the reference engine source myself; no agent key is accepted on the box that holds that checkout. Leg B is therefore accepted on the doer's quoted file-and-line evidence (`tools/server/server-context.cpp:4851-4852`, `:4860-4862`, `:784-800`; `tools/server/server-common.h:481-504`, `:507-510`), not on my own read. This is stated, not papered over.

**What I could verify arithmetically, and it holds:** the probe stores `eval_n = 512` and `eval_tok_s = 110.95724461954885`, which is exactly `512 / 4.61439`. The frozen row derives its printed `111.7` from `512 / 4.584753 = 111.6745`. **Both sides divide the same token count by the elapsed time**, so the compared numbers share one numerator and one timed region. Leg B's nuance — the engine's own printed speed uses `n_gen_steps() = n_gen - 1`, first token free — differs by `512/511 = 1.001957`, about 0.196%, and **does not enter the comparison**, because neither side uses the engine-printed basis. Prefill likewise: probe `978 / 0.11147 = 8773.66` tok/s, frozen row `978 / 0.101778 = 9609.18` tok/s — same numerator again.

**Answer to the comparability question: YES**, sampling sits inside the region whose elapsed time becomes the printed evaluation speed, after the first-token boundary. Our rulers and the reference therefore count the same bookkeeping, and the Gate 10 candidate percentages are method-comparable.

## 4. Zero-card diagnosis of the four Gate 10 stream defects

Record-first cost check done before ordering any machine time: the Gate 10 bank already stores both token streams, so I diffed them myself. Same prompt digest inside each file, same stream length, identical prefix, then a **single-token divergence**:

- gemma-4-e4b: identical for **110 of 512** tokens; at index 110 graded `3756` versus fast `5663`, then both rejoin (`9734`, `568`).
- nemotron-e4b: identical for **11 of 512**; at index 11 graded `1816` versus fast `2864`, then both rejoin (`532`, `6054`).
- qwen35-4b: identical for **20 of 512**; at index 20 graded `6365` versus fast `2716`, then both rejoin (`314`, `58655`).
- llama32-3b: identical for **384 of 475**; at index 384 graded `279` versus fast `264`, and the following tokens also differ (`5627` versus `33862`) — no immediate rejoin.
- phi4-mini, the fifth valid face: identical throughout, stream match true.

**Located fact:** on four faces the two paths produce different words at one position, on the same prompt and the same wheel. **Mechanism hypothesis, unverified:** a near-tie at argmax, where the harness path and the bare loop take different floating-point routes. The bank does not store logits, so the hypothesis is not proven here and no new run is ordered for it tonight; the location is proven, the cause is not. This finding also bears on C13: greedy output on those four faces is not stable across the two paths even at one fixed wheel.

## 5. Data retained, no anchor action, no ask

- Decode median **-0.535192%**, prefill median **-1.615735%**, both systematic (the prefill first-excluded spread is only 32.886 tok/s, about 0.35%). Recorded as data in this card.
- No face changes side of the operator's 80% decode target under either deviation: mistral-7b fast stays above, graded stays below; phi4-mini and llama31-8b stay below on both rulers. **No ask is made**, because no blocked work waits on an anchor edit.
- The ruler decision remains the operator's and remains open: four faces have no candidate row, and the published mistral row is named not reproduced in RULING-4525.

## 6. Verdict

**GREEN WITH FINDINGS.** GATE 9B published as delivered: `ONE_SAMPLE_MISS`, no anchor change. The anchor stands unchallenged under the pre-registered disposition; the comparability question is answered yes with the numerator nuance named; the four stream defects are located at a single token each, with the cause still a hypothesis.
