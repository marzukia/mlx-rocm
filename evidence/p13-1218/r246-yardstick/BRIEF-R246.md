# ORDER R246 — the yardstick test for the window-A level shift: reference engine, then our unchanged build, then the reference again, gated face only

ISSUED 2026-12-23T09:09:40ZZ by Cloudy (box clock read in the same turn as RULING-4358). Prompt: "R246". Bank to `evidence/p13-1218/r246-yardstick/`.

## WHY

R245 measured an unexplained, statistically solid level shift confined to ONE face in ONE timing region: window A on the gated face sits +5.4 to +7.9 per cent above its 12-22 bank (6 to 11 standard errors on each of three rounds), with the output digest, cache counters, wheel md5 and driver md5 all identical to the bank. The same face in the heavier region moved +2.22 per cent, and the other six faces moved +0.23 to +2.94 per cent. Until that shift is named or bounded, no percentage can be graded from any session, which is the only thing standing between the lane and a decision on the pull request.

**This is diagnostic work, so it runs on my order. It is NOT a ruler change:** the anchor values in `harness/pins/llama-anchors-9070xt-1209.json` stay frozen and untouched, and a same-session yardstick reading is context beside the grade, never the grade.

## ASSETS ARE ALREADY RESOLVED — do not re-search

`evidence/p13-1218/r242-repeat-control/ASSET-RESOLUTION.md` (branch `candidate/r242-repeat-control`, banked by you at 40fcce9c) records, with a bounded search log: server md5 `3c1f5c632b780f3ec521526ed8a96f6b` at `<HOME>/llama.cpp/build-rocm/bin/llama-server`, and the Phi-4-mini Q8_0 GGUF md5 `638ab78d9a60d636c768b0f0dbf9dcf7` in the huggingface snapshot cache. Re-verify both md5s in the preflight (one line each), then go straight to the phases. Do NOT substitute a different build, binary or model form: if either md5 does not verify, STOP and report.

## DESIGN — sequential phases, one session (the two engines are not co-resident on this card)

1. **R1** — reference: `llama-server` from the banked build, `-ngl 99 -t 8`, bounded config `--ctx-size 2048 -cram 512`, `/completions` with `max_tokens=1`, `temperature=0`, `ignore_eos=true`, `cache_prompt=false`, the raw identity prompt, **`prompt_n` must print 978** or the phase is void; 11 measured repetitions, steady median plus spread.
2. **O** — ours: control wheel `637ff91e27b1ed966bec41335bd6e674`, **window A** driver `827fc065c4d507d7549af16a45b98846`, gated face, one discarded warm-up, 21 steady repetitions, per-rep wall, region name beside every wall, cache counters, logits digest, stream digest.
3. **R2** — reference again, identical form to R1.
- Between phases, poll device free memory until it stops falling and print the settled value with the sample count (the single post-teardown sample proved nothing, banked control).
- Device-scoped occupant check before the session; dry run printing the resolved command lines plus both asset md5s before any clock starts.

## READS, PRE-REGISTERED

Denominators stated in words so they cannot be mixed: the frozen anchor face for this job is **101.778 ms** (978 tokens at 9,609.1 tok/s); our bank is **134.6331-136.1432 ms** in window A.

- **(a)** Reference inside plus-minus 5 per cent of 101.778 ms in BOTH phases **and** our control 5 per cent or more above its bank: the yardstick is stable and the shift is inside our window-A path. The hunt becomes a code-level question in that region on that face, with the reference as referee, and no percentage from a shifted session is comparable with the 12-22 board.
- **(b)** Reference 5 per cent or more ABOVE its own anchor face in both phases, and ours slow too: the surrounding state moves both engines. Then a same-session yardstick line becomes a mandatory publishing requirement, mechanically, and I bank it as such.
- **(c)** Reference off its anchor while ours sits on its bank: the vehicle is off — print both md5s, the identity gate line and the server log tail, and make no claim about either engine.
- **(d)** R1 and R2 disagree by more than 3 per cent: the bracket is not repeatable, instrument finding first, no defect verdict from this session.

## LIMITS

Expected **90-120 s** of card (11 reference repetitions twice plus one 21-repetition window-A arm at 6.72 s), **hard stop 240 s**, one correction round, abort at the first failed phase and report actual elapsed from your own stamps. One result file per phase; `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, `line-wrap.json`, `verification.env`.

**No percentage anywhere in your terminal** (I compute them), **no machine nouns in any cause line**, no anchor touch, no build, no decode work, no pull request, no vLLM.
