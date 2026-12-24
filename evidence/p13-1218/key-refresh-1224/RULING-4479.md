# RULING-4479 — the operator orders the answer-key refresh and sets the number basis: every figure as of the pull-request build, and no repeat of an 8-millisecond discrepancy class

## 1. The operator's lines, verbatim, with message ids (2026-12-24)

- `1585762958603190274` — **"Yes refresh it"** — authorization to refresh the stale qwen35-4b answer key on the graded prompt. This is the anchor/answer-key act the record said was his alone (RULING-4454 §4, RULING-4455), now given.
- `1585763022658347351` — **"Make sure it's as of the PR build all the numbers"** — the number basis is fixed: every figure that reaches him must come from the pull-request build, or be labelled as not-from-it.
- `1585763067071823874` — **"Link me pr"** — the link, in my reply: https://github.com/marzukia/mlx-rocm/pull/14
- `1585763110952902720` — **"And make sure it's not a 8mil diff again"** — a named class to prevent: two figures compared across artifacts that differ in build, prompt form, or timed region, producing a spurious millisecond-scale gap.

## 2. What is ALREADY on the pull-request build (my own verification of provenance, RULING-4455 at the artifact)

Subject build: `2614117e101a6b4689c145fd4ba2f52808802af5` (the pull-request head), library `libmlx.so` md5 **`30e465268d539206082cfb8a48d07702`**, stamped `0.32.3.dev20261224+2614117e`, one digest in every face file. Reading-leg board, 10 steady repetitions per face, one process per face, my own arithmetic over the raw per-repetition jsons against `harness/pins/llama-anchors-9070xt-1209.json`:

- llama31-8b 212.1358 ms = 167.30 per cent; gemma-4-e4b 164.5404 = 152.72; nemotron-e4b 163.2559 = 132.66; llama32-3b 106.6120 = 113.46; mistral-7b 234.7513 = 109.49; qwen35-4b 240.3745 = 105.36; **phi4-mini 112.4325 = 90.52** (the worst face; the 80 line is 127.2232 ms, parity 101.7785 ms).
- **Seven of seven PASS the 80 line; six beat the reference; phi4-mini does not beat it (10.65 ms short).** Margin test passed on every row (loosest: phi4-mini 14.79 ms against 3 sem 6.97 ms).

**Figures NOT from the pull-request build, labelled so they cannot be mistaken for it:** the R420 cost probe (wheel `dc3b74cd…`, its own build) and the R422/R423 candidate (wheel `fbe10697…`) — those are branch-work measurements of a class cost and a candidate gain, not board or pull-request numbers. This is the same class the operator is warning about, and I bank it explicitly.

## 3. RULING ON THE REFRESH — ordered as R425

The stale key is the gauntlet answer key for **qwen35-4b** (`evidence/gauntlet_k2f-1217/run-manifest-qwen35-4b.json`, staged 2026-12-17). R305 attempt 2 (read (c)) established it is not reproducible on either prompt form, and RULING-4447/4454 established the pin is internally inconsistent: its `prompt_sha` is the **file-text** digest `d28eebde…` (whose natural tokenization is the 996-token unwrapped form) while its `prompt_tokens` says **1005** (chat-wrapped). A refresh must therefore name its own form, or it recreates the defect.

**R425, one session, priced:**
1. **Prompt gate first, before any run:** tokenize the identity prompt with `chat=False` and with `chat=True`; print both token counts and both digests (unwrapped `13dfa6fb…` at 996 tokens; chat-wrapped `c0bbac32…` at 1005, my own grep of the R305 bank) and state which one the seven-face board grades. **Verified by me this turn at the board artifact: the qwen35-4b row is 1005 tokens, `gen_tokens=0`, wheel `30e46526…` — so the graded form is the chat-wrapped one. The board's per-face jsons print a token count but NO prompt digest** (my own read of both attempts' `qwen35-4b.json` key lists), which is one of the axes the operator's warning needs closed: every refreshed row must carry the digest, not just the count. The key being written must carry that digest and that token count, in that row. **Nothing runs until the form is named.**
2. **Reference side:** llama.cpp on the named form, same vehicle digests as the frozen anchors, printing prefill wall, decode rate, and the first 8 plus the full-length generated answer at the key's token length.
3. **Our side, on the pull-request build:** the same face on `2614117e` / wheel `30e46526…`, with the library md5 printed per arm, generating the same length, printing the answer ids and the score checksum.
4. **phi4-mini as the invariance control:** its known class (`logits db90f032… / stream adc48af7…`) must come back unchanged in the same session, so a tooling change cannot masquerade as a key refresh.
5. **Write the new key as a file**, with the old one kept beside it under its own name (paired regimes; the old numbers are never edited away), and a provenance block per row: build head, library md5, vehicle digests, prompt form, token count, prompt digest, job form, timed region named by file:line, and the session stamps.

**Acceptance — the anti-8-millisecond clause (the operator's line, made mechanical):** no refreshed row may be published, and no percentage may move in his line, unless the comparison is between **matched artifacts on every axis**: same build digest on both sides, same prompt form and digest, same token count, same job form, same named timed region. Any remaining old-versus-new difference must be printed **in milliseconds with its cause named** (build, prompt form, or region), and both figures kept labelled. If the refresh moves qwen35-4b's percentage, I show the old and new side by side, never one headline. **The frozen anchor RATE table is not part of this authorization** — the refresh may replace the expected answer stream, it may not re-point a reference rate; that stays a separate act of his, and if a rate looks wrong I file it as a question, not a change.

**PRICE: 4 runs (reference qwen35, our qwen35, phi4 control, plus one tokenization gate that costs no card) — ~3 to 5 minutes of card, hard stop 15 min.** Bar and anchors unchanged; this is a data-freshness act, not a gate change.

## 4. STATE

- Pull request: **https://github.com/marzukia/mlx-rocm/pull/14** — head `2614117e`, base `main`, open, zero reviews, merge blocked pending his approving review. Second open PR (#20) is franky's lock-release fix, based on my record branch.
- Record: `e851161c` on both copies, with this order banked on top.
- In flight: R423 (screening round on the candidate build, ~2-3 min), then R424 (improved build, ~6 min). R425 (the key refresh) takes the card between them; sequencing after R423's bank so the card stays single-holder per round.
- **New record gap banked, mine to close:** the board's face jsons carry `prompt_tokens` but no `prompt_sha256`, so a digest-level mismatch between a key and a board row is currently invisible in the artifact. R425 must write the digest into the refreshed rows, and the next board round adds it to the face jsons (a tool change, no card).
