# GATE0b contained-head rerun

## Verdict

`LEVER_CONFIRMED` for the wide route on the contained record head. Both arms returned `rc=0`, `valid=true`, and `stream_bank_match=true`.

## Protocol and provenance

- Record head: `73612abfb1d70b993aff3ac27c980aa55dd5fcc3`; wheel version `0.32.3.dev20261227+73612abf`; wheel MD5 `43dae2d937817f59a721665c4005dc29`; SHA-256 `e1e4de435468acc68b507651338b2dd5ed3fc912f8eb1b3df9385ae8c3dd940c`.
- Device: RX 9070 XT, gfx1201, ROCm 7.7, 16 GB; GPU[0].
- Face: phi4-mini; wrapper OFF; `R70_REPS=6`, cold rep excluded, five steady pairs; session `2026-12-27T23:14:00Z` to `2026-12-27T23:15:28Z`.
- Probe: `r452_decode_probe_gate0b.py`; original MD5 `b6a53ea54c336a09cf768bbf8fe66bd1`; scrubbed MD5 `b6a53ea54c336a09cf768bbf8fe66bd1`; `stream_bank_scope=first_token`; eight-token output gates passed.
- Raw files were scrubbed in place; original MD5s and replacement counts are in `scrub-manifest.json`.

## Results

- Untreated: lane `91.5842574390 tok/s` = `81.9913%` of the printed `111.7 tok/s` anchor; gen basis `91.7634829917 tok/s` = `82.1517%`; median decode wall `5579.561535 ms`.
- Opt-out (`MLX_QMV_NO_WIDE=1`): lane `76.2611302414 tok/s` = `68.2732%` of the anchor; gen basis `76.4103692438 tok/s` = `68.4068%`; median decode wall `6700.661246 ms`.
- Paired opt-out minus untreated: median `+1111.688464 ms`, mean `1128.215024 ms`, sample SD `42.854623 ms`, 3-SE `57.495510 ms`; the absolute paired delta exceeds 3-SE.

## Scope

This confirms the wide-route lever on the contained-head pair. It does not clear the seven-face 80% floor, the battery score gate, the answer key, or the merge gate. RULING-4646 remains a BRANCH ITEM. No gate, anchor, answer-key, merge, deploy, or vLLM change is made.
