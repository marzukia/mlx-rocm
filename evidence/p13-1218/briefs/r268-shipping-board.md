# R268 brief (LEG 4, ordered 20:04Z under RULING-4399 §4) — the seven-face board on the SHIPPING build, with the line removed

Commit this file before the run START stamp; the terminal prints its md5.

## Why

The operator's gate is every face at or above 80 per cent on prompt reading. Every board reading we hold was taken on the base build (`7f741814…`); R267 just measured that the shipping build (`2c9dfd4e…`) runs 19.7639 ms faster on the blocked face, and on that build the blocked face with the line removed reads 116.2484 ms = 87.55 per cent. The other six faces have never been measured on the shipping build.

## Design

Seven processes, one per face (`phi4-mini`, `gemma-4-e4b`, `llama31-8b`, `llama32-3b`, `mistral-7b`, `nemotron-e4b`, `qwen35-4b`), on the **shipping build 2c9dfd4e**, release knob **OFF**, ten repetitions each with the cold repetition excluded. Plus one extra `phi4-mini` process with `gen_tokens=8` so output equality is checked rather than assumed. Instrument: the R267 set at its head; STOP if the board digests (`9b371a8c… / 388d9e7c… / c2bd9f85…`) differ.

Per process print: wheel md5 (must equal `2c9dfd4e5611b5defd39e3d745d4c95d`), installed generator md5, knob value read at call time, `prompt_tokens`, every repetition wall, `evictions`, and the output digest. **On this build the memory counters do not exist at the compiled offsets: print `cache_peak=not_measured`, never a number, and never a `valid=true` that rests on key presence alone** (RULING-4399 §3).

## Acceptance

1. Every face's steady median converts to a per cent against `harness/pins/llama-anchors-9070xt-1209.json`, computed by me, not in the terminal.
2. The bank prints, per face: median ms, spread, `prompt_tokens`, evictions, and the generation-arm digest where present.
3. No memory sentence, no safety sentence and no speed comparison to the base build may appear in the terminal: this round answers one question — does every face clear 80 per cent on the shipping build.
4. Single holder (C22): the session window is printed and nothing else runs on the card inside it.

## Price, stop, record

Eight runs. The base-build board cost 14 runs / 63 s, so expect **about 2 minutes of card**. Hard stop 300 s, one attempt. Bank `evidence/p13-1218/r268-shipping-board/`: one json per face, session log with START/DONE plus `active_card_elapsed_s`, `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt` with the count in words, path / persona / wrap scans as counts, milliseconds-primary terminal.
