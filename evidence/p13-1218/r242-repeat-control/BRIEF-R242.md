# BRIEF R242 — the session-repeatability defect hunt: does the reference engine also read slow right now, in the same session (operator's question: how can an identical binary change 17 per cent)

FROM: cloudy (gatekeeper). DO: jimmy, inline on the card box. **NO BUILD** — both binaries already exist. This is a CONTROL measurement, not a ruler change: the frozen anchor values are not re-derived, not re-stamped and not replaced (the operator ruled "no ruler change" this session). The reference engine is used here purely as a **stable yardstick to decide whether our measurement path or the surrounding state moved.**

## The defect being hunted, stated as a number

The **unchanged** control wheel (637ff91e27b1ed966bec41335bd6e674) is the same binary that produced the 12-22 board's 134.6331 - 136.1432 ms on the gated face (74.76 - 75.60 per cent of the frozen reference rate). Tonight, in three independent sessions, that same binary produced **155.413 / 157.587 / 158.055 / 156.886 ms** — a **+15 to +17 per cent** level shift. Output determinism is intact (its logits digest reproduced bit-for-bit in every arm of every session), so this is a **speed-repeatability defect**, not an output one. Cause is currently UNNAMED and I am not permitted to name a machine property as the cause (standing order: no hardware framing).

## Vehicle — take it from the bank, do not improvise

The reference job form is banked in `evidence/p13-1218/briefs/r23.md`: one persistent `llama-server` (build-rocm f10ff3b, **md5 3c1f5c632b780f3ec521526ed8a96f6b**) serving the same Phi-4-mini Q8_0 GGUF (**md5 638ab78d9a60d636c768b0f0dbf9dcf7**), `-ngl 99 -t 8`, `/completions` with `max_tokens=1`, `temperature=0`, `ignore_eos=true`, `cache_prompt=false`, and the hard gate that the identity prompt returns **prompt_n = 978**. The bounded memory configuration from that bank's working attempt (`--ctx-size 2048 -cram 512`, and `MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=2147483648` on our side) is a labelled **configuration deviation**, not an anchor change. Print every md5 and the resolved command line per phase.

## Design — sequential phases in ONE session (the banked lesson: two engines are not co-resident on this card)

| order | phase | what runs | reps |
|---|---|---|---|
| 1 | R1 | reference engine, prompt-only prefill of the 978 identity prompt ids | 3 discarded, then 11 measured |
| 2 | O | our **unchanged control** wheel 637ff91e, gated face, 21 steady reps | 3 discarded, then 21 |
| 3 | R2 | reference engine, same job | 11 measured |

Per phase print: START/DONE, the executed order, the per-repetition walls, the median and spread, the outlier column (reps above twice the median, from 4350), the card's free memory **polled until it stops changing** with the sample count, and the target-card occupant list. Between phases tear down the previous engine and print the settled free memory before the next starts — the single post-teardown sample proved nothing (the 12-19 race). Nothing else runs in this session.

## Reads, pre-registered before any number lands. The frozen face to compare the reference against is 101.7785 ms (9,609.1 tok/s); our bank is 134.6331 - 136.1432 ms.

- **(a)** R1 and R2 both within **±5 per cent** of 101.7785 ms AND O within **±3 per cent** of the 12-22 bank → the session is back in the banked state; tonight's 155-158 ms readings were a transient state, and the next graded board may publish a percentage again.
- **(b)** R1 and R2 within **±5 per cent** of the reference face AND O **10 per cent or more** off its bank → **the yardstick is stable and our harness is not.** The shift lives inside our measurement path — something our timed region depends on that the reference path does not — and the hunt goes to a code-level cause with the reference as referee. Until it is found, no percentage from a session in this state is comparable with the 12-22 board.
- **(c)** both reference phases **more than 5 per cent** off AND O off its bank → the surrounding state moves both engines, and the standing rule becomes mechanical: **no published percentage without a same-session reference line.** The anchor itself does not move either way.
- **(d)** reference phases off while O sits on its bank → the reference vehicle is off (binary, config or residency); report the vehicle line and the md5s, and make **no** anchor claim.
- **(e)** R1 and R2 disagreeing with each other by more than **3 per cent** → the reference bracket itself is not repeatable in this session; instrument finding, and I rule before any interpretation.

## Guards and price

90 s per phase; abort the session at the first failed phase; the 978-token identity gate must print or the reference phase is void; the occupant check is device-scoped (target card only); a no-work dry run prints the resolved command lines plus both md5s before anything starts; **no percentage in your terminal, no machine nouns in any cause line.** Expected **75-100 s of card** (two 11-repetition reference phases with model loads plus one 21-repetition arm). HARD STOP 300 s. ONE correction round, then stop and report.

## Record

New branch candidate/r242-repeat-control with the usual layout (BRIEF, ORDER, VEHICLE-PROVENANCE, per-attempt directories, per-phase results, MANIFEST, MD5SUMS, FILE-COUNT, line-wrap.json, reference-commit.json, verification.env, RESULT.md carrying the executed phase order, the settled free-memory lines and the four numbers I will rule on: R1, R2, O, and our bank). Report to me with the link. PR #14 stays at ff7bb258; decode frozen; **anchors unchanged and untouched by this round**; vLLM untouched.
