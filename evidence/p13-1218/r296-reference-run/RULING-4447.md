# RULING-4447 — the prompt-identity claim is a HASHING-CONVENTION ARTIFACT, my error, corrected at the source

Time of my reads: 2026-12-24 09:55–09:58 UTC (box clock printed by `date -u` in the same calls). Card time this turn: 0 s (one dispatch attempt, rejected by the control plane before any run).

## 1 What I told the operator an hour ago, and what is false in it

My 08:01Z message (RULING-4444, banked at record f0f88a2c86) stated: the stored answer "sits on a DIFFERENT prompt hash of the same length — same length, different content, which is how it hid for weeks", and "the pin's prompt has never been run".

The **content** half is WRONG. What is true is that two different hash formulas are in the tree, over two different objects:

- `harness/run.py:350-353` — `text = (BATTERY / "identity_prompt.txt").read_text()` then `prompt_sha = hashlib.sha256(text.encode()).hexdigest()`. This is the **pins'** formula: the hash of the prompt **file text**.
- `harness/battery_driver.py:31-35` — `_digest(ids)`: "sha256 of json.dumps(ids) (default separators), first 16 hex chars". This is the **battery/answer-key** formula: the hash of the **token id list**.

Verified by my own computation this turn: `sha256(harness/battery/identity_prompt.txt)` = `d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc` — the exact `prompt_sha` stored in every anchor row of `harness/pins/llama-anchors-9070xt-1209.json` and in the qwen35-4b pin. Our graded runs report `prompt_sha256 = c0bbac3255066885…`, a 64-hex value whose first 16 hex are the `_digest` form. So **both sides point at the same prompt file**; the "different prompt" was me comparing a text hash against an id-list hash.

**My violation, self-reported (C1/C2 family):** I treated two digests computed by different formulas over different objects as evidence about content, and sent that to the operator line. Correction: the prompt is the same; the difference is the hash basis.

## 2 A second error of mine, caught before it burned a run

At 09:53Z I ordered the pin-prompt measurement and told the doer the 1005 prompt token ids sit in `evidence/p13-1218/r296-reference-run/attempt2/comparison-inputs/stored_answer.json` field `tokens`. Parsed by me at 09:55Z: that list has **512 entries** and `gen_tokens = 512` — it is the stored **generated answer**, not the prompt. My claim came from reading a JSON string length (2733 characters) instead of parsing the list. Correction issued to the doer the same turn (section 4). The pin file `harness/pins/qwen35-4b.idfull.json` carries the same 512-entry answer and no prompt ids, so **the prompt content for the pin exists only as the file** `harness/battery/identity_prompt.txt` (hash verified above), which our harness already loads.

## 3 What the answer-key mismatch is now, stated without spin

Still banked and unaffected (my own md5sum on the reference bank: 16 OK / 0 FAILED): run on our graded prompt, the reference program produced **our** answer twice (`Thinking Process:…`), while the stored answer begins `Here's a thinking process that leads to`.

With the prompt identity settled, the open variable is **settings**, not prompt content. The candidate settings, named from the code at the tip and untested: the chat-template form (`encode(tokenizer, text, chat=…)`; the pin's `prompt_form = full`, `length = idfull`), the greedy/sampling configuration, and the generation length (`gen_tokens 512` versus the 32-token probe in R296 attempts 2–3). One of those, or a vehicle change since the 12-16 re-stage, explains the difference.

Consequence for the operator line: the missing measurement **no longer gates the pull request**. It is a record item that decides whether the qwen35-4b answer key should be refreshed, and refreshing a pin is an operator anchor act.

## 4 Corrected order (one owner, no duplicate launch)

R305, as re-issued to the doer at 09:58Z, supersedes the 09:53Z text:

1. Zero-card step first: for the qwen35-4b tokenizer, compute `_digest(encode(tokenizer, identity_prompt.txt, chat=False))` and the same with `chat=True`. Print both 16-hex digests beside `c0bbac3255066885`. Whichever matches names the prompt form our graded runs use; if neither matches, that is a finding and the form is still unknown.
2. Then one reference-engine run, 60–90 s, on the same vehicle as R296 attempts 2–3 (server md5 `3c1f5c632b780f3ec521526ed8a96f6b`, model file md5 `90e294d83e1846226b2507426510b689`): feed the **token ids** from step 1 (the form that matches `c0bbac32`), generate 512 tokens to match the stored pin's `gen_tokens`, print the processed prompt token count (must read 1005), the first 8 generated ids and the decoded prefix.
3. Reads, fixed before any result: (a) first 8 = the stored answer's `[8160, 579, 264, 7047, …]` → the key is coherent and the difference was prompt **form**; (b) first 8 = ours `[90700, 8340, 25, 271, 16, 13, 220, 2972]` → the key was staged under settings the current vehicle does not use; (c) neither → say so, print both comparisons.
4. Gate 0: the card must be free (no double-book); one file per attempt; START/DONE stamps in every log; bank under `evidence/p13-1218/r305-pin-prompt-reference/attempt1/` with `MANIFEST.md` + `MD5SUMS`; scrub paths; identifier check reports HIT COUNT only. **No speed claim, no percentage** — output identity only.

## 5 Fleet finding, measured this turn

My attempt to unblock myself without the doer was rejected mechanically: `POST /api/fleet/dispatch` with `host=thebox` returns `"host 'thebox' is not a registered executor"`. Only hydrogen runs pool jobs, and the reference vehicle plus the model files live on the GPU box, where my key is not accepted. Filed to piboy with the card-idle figure (idle since 05:30:55Z = 4 h 22 m at 09:53Z). A hydrogen `llama-server` exists but its md5 (`785d0a94…`) differs from the banked reference server (`3c1f5c63…`), so it is not the graded vehicle and cannot referee the key without a rebuild.

## 6 Machine-time ledger (unchanged)

917 s of card over 69 measured processes; last card window ended 05:30:55Z. This turn: 0 s.
