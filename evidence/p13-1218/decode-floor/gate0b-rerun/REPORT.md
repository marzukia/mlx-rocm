# GATE0b same-wheel rerun

## Verdict

`LEVER_CONFIRMED` for the wide route on this pair. Both arms returned `rc=0`, `valid=true`, and `stream_bank_match=true`.

## Protocol and provenance

- Wheel: `7561f76800808802b65e8e639e4d7b42`; probe: `b6a53ea54c336a09cf768bbf8fe66bd1`.
- Face: `phi4-mini`; wrapper OFF; `R70_REPS=6`, cold rep excluded, five steady pairs; session `2026-12-27T21:38:02Z` to `2026-12-27T21:39:30Z`.
- The diagnostic probe copy records `stream_bank_scope=first_token`. The original probe compared the full 512-token stream with the banked first-token key `3cb65cad26f0a517`; the copy compares the first generated token with that key while retaining full-stream stability checks.
- Both arms have complete records, stable streams, valid counter layouts, `PROVEN` instrument provenance, and eight-token output gates with stream `adc48af7fc0a03dc`.

## Results

- Untreated: lane `91.6178046777 tok/s` = `82.0213%` of the printed `111.7 tok/s` anchor; gen basis `91.7970958806 tok/s` = `82.1818%`; median decode wall `5577.518494 ms`.
- Opt-out (`MLX_QMV_NO_WIDE=1`): lane `76.0489333789 tok/s` = `68.0832%` of the anchor; gen basis `76.1977571232 tok/s` = `68.2164%`; median decode wall `6719.357883 ms`.
- Paired opt-out minus untreated: median `+1145.311599 ms`, mean `+1153.804433 ms`, sample SD `29.871854 ms`, 3-SE `40.077298 ms`. The absolute paired delta exceeds 3-SE.

## Scope

This confirms a big wide-route lever on the GATE0b pair. It does not clear the seven-face 80% floor, the battery score gate, the answer key, or the merge gate. No gate, anchor, answer-key, merge, deploy, or vLLM change is made.

## Artifacts

- `raw/untreated/phi4-mini-unprofiled.json` and `raw/optout/phi4-mini-unprofiled.json`: both required raw result files.
- `raw/untreated/probe.log` and `raw/optout/probe.log`: raw probe logs with MD5s recorded in `gate0b-analysis.json`.
- `session.log`, `r452_decode_probe_gate0b.py`, `r453c-gate0b-rerun.sh`, and `gate0b-analysis.json`: protocol, probe, driver, and recomputation.
