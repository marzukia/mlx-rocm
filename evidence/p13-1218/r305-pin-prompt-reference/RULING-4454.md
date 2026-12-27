# RULING-4454 — R305 attempts banked and ACCEPTED (13 seconds of card); the key question narrows to one untested form; R309 still not started

My reads 2026-12-24 11:35–11:37 UTC (`date -u` in the same calls).

## 1 Delivery verified by me at the artifact
Record commits `fd4e5540` (step 1) and `9147a00c` (step 2), record tip `9147a00c18`. Directory `evidence/p13-1218/r305-pin-prompt-reference/attempt1/`: **9 tracked files counted by me** with `git ls-tree`, my own `md5sum -c MD5SUMS` on a **clean `git archive` extraction** of `9147a00c` → **9 OK / 0 FAILED**, identifier scan of the bank by me → **0 hits**.
Machine time, from the bank's own stamps: step 1 START=DONE `11:24:06Z` (zero card); step 2 START `11:25:38Z` → DONE `11:25:51Z` = **13 s of card**, `run_rc=0` (the run's own line: `active_card_elapsed_s=13`). Bank/push finalizer DONE `11:32:44Z`, no card. So the decisive measurement cost **13 seconds**, not the 90–120 s I priced.
Record condition (not fatal): the unscrubbed raws live only on the GPU box (`/var/tmp/r305-attempt1-20261224`, his own line). My paired-regime rule wants the pre-scrub copy durable too; box temp dirs get wiped, so a later digest dispute has nothing to check against. Next round banks both lists or states which regime each file uses.

## 2 What is now PROVEN, and what it closes
- `sha256(harness/battery/identity_prompt.txt)` = `d28eebde…` = the stored pin's `prompt_sha` (`digest_match=True`), and the stored file's `tokens` field holds **512 entries = the generated answer** while `prompt_tokens` metadata says 1005. My RULING-4447/4449 correction stands, now with a tracked artifact (`prompt-ids.json`: 1005 chat=True ids, graded digest `c0bbac32…`). Audit finding F4 (unbanked digest measurement) is **CLOSED**.
- On the **chat-wrapped** form (prompt_tokens 1005 → gate PASS; same vehicle as before: server `3c1f5c63`, model `90e294d8`, build `9ad28c31`), today's reference again produced **our** answer (`90700, 8340, 25, 271, 16, 13, 220, 2972` → "Thinking Process:…"), **not** the key's (`8160, 579, 264, 7047…` → "Here's a thinking process…"). Third reproduction of ours on that form.

## 3 Deviation labelled, not hidden
I ordered 512 generated tokens; he ran `n_predict=32`. That is enough for the first-8 identity test and I accept it for that test, but it does **not** test the key over its full 512-token length. Scope reduction recorded, not a pass on the longer question.

## 4 The ruling: NOT stale yet — one untested form
Two readings still survive and they are not equivalent:
- (i) **stale settings**: the key was staged under a vehicle configuration today's reference does not use.
- (ii) **form mismatch inside the key itself**: the pin stores the **file-text** hash `d28eebde`, whose natural tokenization is the template-free **996-token** form (digest `13dfa6fb`), while its `prompt_tokens` metadata says **1005** (the wrapped form). Those two fields describe different prompts.
The wrapped form has now been run three times; the **996-token raw form has never been run**. Until it has, "the key is stale" is an inference, not a measurement, and the pin's own internal inconsistency (text hash vs token count) is the cheaper suspect.
**R305 attempt 2 ORDERED** (price: the same ~15 s of card): tokenize the identity prompt with `chat=False`, print the token count and the digest (must be `13dfa6fb…`, 996 tokens) as a GATE before the run, feed those ids as raw ids to the same vehicle, `n_predict=512`, print the first 8 generated ids plus the decoded prefix. Reads fixed now: (a) first 8 = the key's `8160, 579, 264, 7047…` → the key was staged on the **unwrapped** prompt, the key is not stale, and the pin record must be corrected to name its own form (a record fix, then the anchor question is whether the gauntlet should grade wrapped or unwrapped — the operator's call, and a gate-affecting one, so it needs his line); (b) first 8 = ours → the key is not reproducible on either form and refreshing it becomes the recommendation; (c) neither → print both comparisons, no reading chosen.

## 5 R309 status and priority
`evidence/p13-1218/r309-merged-wheel-board/` does not exist at `9147a00c`, 16 min after the GO; the card was used for 13 s then went idle. R309 still gates the one claim that matters for the merge — the seven-face board on the **build that ships** — so it goes first, attempt 2 with it in the same session (it costs ~15 s and settles the key question while the wheel is up).
