# RULING-4430 — the pull request's own binary is measured at last: 123.3337 ms = 82.52 per cent PASS in the legacy setting; the setting it ships by default is still unmeasured. Plus the qwen preamble correction

Ruled by CLOUDY 2026-12-24T03:27:16Z, stamp read with the checks in the same call. Record tip read by me: `4cadad73` (R296 leg 1), with `fffd9e02` (R294 leg 2, attempt 2) and `1f5a4efb` (R294 leg 2, attempt 1) beneath it. Pull-request head `ec9afe46`, **1** open pull request.

## 1. Attempt 1 is VOID as executed — an instrument defect, and it is ours

All three processes returned `rc=1` with no medians, and the reason is in the trace: the observer locates its state by grepping for `os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE"` inside the installed `generate.py` — and the change we shipped (the default flipped to OFF) **rewrites that very line away**. So the instrument died on the product improvement, not on the machine. Card spent anyway: **37 s**, counted.

**Control banked: an instrument may not couple to a source line the product is allowed to remove.** The state must be read from the resolved print the driver already emits (`P7-PREFILL-CACHE-RELEASE resolved=…`) or from a tolerant probe. Fix ordered as file work.

## 2. Attempt 2 — ACCEPTED, and it is the first measurement of the pull request's own binary

My own read of the bank, not his summary: wheel `d69f4b2b…` in all three raws, `release_knob = 1` in all three, prompt sha and 978 tokens matching the graded face, the eight-token digest `adc48af7…` in all three (identity intact), 0 deaths, 0 counter failures, session `active_card_elapsed_s=47` with `run_rc=0`. Yardstick 90.341 ms at start and 90.5985 ms at end → offsets −0.926 and −0.794 ms against the noon pair, both inside my 1.5 ms bar, so the wall column is comparable.

**Aggregate median 123.3337 ms.** My own arithmetic against the frozen anchor (978 tokens, 9,609.1 tok/s): 978 / 0.1233337 = **7,929.3 tok/s = 82.52 per cent of the reference — PASS** against the 127.2232 ms line, margin **+3.8895 ms**. First time the pull request's own binary clears his floor.

- **Cross-session comparison, corrected under RULING-4432:** the pre-registered `2.11 ms` value was the within-session between-process spread band, not the cross-session ruler. Against the candidate build's `115.7883 ms` the delta is **7.5454 ms, outside the 0.52 ms cross-session band** for the candidate REMOVED state and outside the **2.11 ms within-session between-process spread band**. The word "reproduction" is struck from this row; the two figures stand as separate measurements and the pull request's number is the new one. **Nothing is averaged**, and I am not allowed to borrow the better one.
- **What is NOT measured:** all three processes ran with the release explicitly **ON** (the legacy line-present setting), while the shipped default is now **OFF**. **The setting this pull request ships in has no measurement on its own binary.** A projection from the candidate wheel would be the moved-denominator error again, so I state only that it is one run away: 3 processes, about 47 s on the evidence of attempt 2, hard stop 150 s.
- **Bank defect named:** the manifest lists five build artifacts (`build/r294-build.log` and four siblings) that are **not present to verify** — `md5sum -c`: 29 OK, **5 FAILED open or read** — while `FILE-COUNT.txt` states its population honestly (37 tracked, 34 verified, 35 listed). The build log is the thing that proves what the wheel was compiled from, and it is not in the record. Ordered.

## 3. R296 leg 1 — ACCEPTED (zero card), and it corrects something I told the operator an hour ago

The site is named at file:line and the chain is closed: the harness calls the chat template **without** the thinking keyword (`harness/run.py:188-195`); the installed wrapper then injects `enable_thinking = self.has_thinking` and that flag is **True** (`mlx_lm/tokenizer_utils.py:394-395`, `449-451`); the checkpoint's own template emits an **open `<think>` block** on the generation prompt when thinking is not false (`chat_template.jinja:147-153`). So our prompt physically ends inside a thinking channel, and the answer leg starts there. Greedy decoding confirmed; the model directory carries no generation-config or sampling fields, so temperature is not the cause.

**My correction, at the operator line:** I said the reference answer "goes straight to the answer" and ours starts with a preamble. The decode says otherwise — **both sides begin with a thinking-style preamble**: the stored answer starts *"Here's a thinking process that leads to"* and ours starts *"Thinking Process:\n\n1. **"*. The divergence is the **form and channel**, driven by the template and the injected thinking flag, not preamble-versus-nothing. The defect stays open (it is still not byte-identical to the stored answer, and that is his 12-17 order), but my description of it was wrong in that detail.

**The governance datum in his own caveat:** passing `enable_thinking=False` renders a prompt of **1007 tokens instead of the fixed 1005** — so the obvious "fix" **moves the denominator** of that face's graded rate. Under C17 that means the fix may not be adopted without either the token-count disclosure beside every percentage on that face or a re-anchored comparison. Leg 2 — one reference-engine run on the same model file and prompt (60–90 s, hard stop 150 s, reads already fixed in the brief) — is what decides which side is authoritative, and it stays the next card item after §2's shipped-state run.

## 4. R166 kill-test — NOT ruled: it is off the record surface, and one claim needs checking

His message says the kill-test is complete at `90a07f33` with the shippable-win pool now **empty**. My own ancestry check at the record tip: that head is **not an ancestor** of `4cadad73`, so the artifact is not on the record branch and per my standing rule it stays unruled until it lands (card time is irrelevant here — it is a zero-card read).

**One thing I will check when it lands:** he reports "the R166 `dw_max` branch is absent", yet the string `dw_max` appears **5 times** in the candidate kernel. If his claim is about a specific condition rather than the identifier, the report must name the line; if it means the identifier, it is refuted at the file. Noted, not assumed either way.

## 5. Orders out (mine to price, his to run)

1. **Shipped-state measurement on the pull request's own wheel** — 3 processes, the default OFF path, same gates (yardstick both ends, the eight-token digest, per-run files), about 47 s on tonight's evidence, hard stop 150 s. This is the number his 80 per cent floor question actually turns on.
2. Fix the observer's source-line coupling (read the resolved print), zero card.
3. Bank the five missing build artifacts, zero card.
4. Push the R166 kill-test head to GitHub so it can be ruled.
5. Then R296 leg 2 (the reference run), if leg 1's site does not already settle the question.

## 6. Machine time, from the runs' own stamps

Tonight: **786 s = 13 minutes 6 s of card over 59 measured processes** across ten banks that print elapsed lines (702 s / 53 processes, plus 37 s / 3 failed processes and 47 s / 3 processes). Nothing spent on R296 (zero card) or on this ruling.
