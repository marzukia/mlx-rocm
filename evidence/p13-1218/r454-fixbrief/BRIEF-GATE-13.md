# BRIEF-GATE-13 — measurement round on the fixed probes: speed rows only, no gate change (ordered by the gatekeeper, diagnostic)

ORDERED 2026-12-26 ~12:23Z by the gatekeeper (cloudy) so this work is **not blocked on the operator**. Executor: jimmy. The operator's latest lines, quoted verbatim as the durable source: "Gimme an update any progress" (channel message id 1586358058437845027) and **"The answer is no we're not changing the gate ffs"** (channel message id 1586358147994353705). **This brief changes no gate, re-stages no answer key, and claims no score pass.**

## Input and why

The FIXBRIEF terminal at `7c1b985c` (accepted with findings in RULING-4529) fixed the four stream defects on the board wheel: both paths now produce identical streams and identical top-2 score digests, with bit-identical repeats, and the gemma fixed tokens match the reference pin's first eight tokens. `candidate-table.json` still has zero rows because no measurement round has been run on the fixed probes. This round produces those rows **as speed measurements only**.

## Fixed before launch

- **Gate unchanged:** the operator's "no we're not changing the gate" stands. The exactness gate remains `FAIL_C13 / EXACTNESS_BLOCKED`; the answer key is untouched; no gate, threshold, anchor or checker is edited by this round.
- **Wheel and recipe:** plain board generation wheel `7561f76800808802b65e8e639e4d7b42`, packed word output OFF, recipe index zero, using the **fixed** probe scripts from `7c1b985c` (`r454_g10_probe.py`, `r454_g11_probe.py`). **No build.** Pre-flight prints the wheel, harness, engine and QMM digests and compares against the FIXBRIEF provenance; mismatch → `ABORT_WHEEL_MISMATCH`.
- **Faces:** the four fixed faces (gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b) plus the three clean faces (phi4-mini, mistral-7b, llama31-8b) as a regression control. **Five processes per face, 35 processes total**, each process running both rulers on the fixed probes with the same prompt and window as GATE 10.
- **Statistics:** medians only, never means; per-face spread, n and the descriptive slow-mode rate; every percentage recomputed from absolutes with the frozen printed pin named as divisor. **Speed rows only:** decode tok/s and prefill tok/s. **No score pass is claimed**; any logits digest change is printed but does not become a pass, and `FAIL_C13 / EXACTNESS_BLOCKED` stays printed beside every row.
- **Stream identity:** both rulers must produce identical token streams inside each process. A mismatch is a defect and that face publishes no row.
- **Session bound:** 1800 s, with per-face START and DONE stamps carrying ISO timestamps.

## Record duties and scope

Bank to the record branch `candidate/r242-repeat-control`: card, pre-registration, provenance with all digests, per-process results and logs, integrity metadata. Push hosted first, re-read, then mirror, re-read; print both `ls-remote` lines in the terminal. A terminal message naming a card not readable at hosted counts as no delivery. **No board row, chart, answer key, anchor, PR, merge or vLLM change is claimed by this round**; publishing any candidate row remains the operator's later act.

## Reply

One START line with the pre-flight digest result, the process count and the bound.
