# Design principles

Binding for all work in this repo: code, fixes, review, harness.

## 1. Generalise — no family patterns in the code

Kernels are generic parameterised implementations driven by model-config values (head counts, KV heads, GQA ratio, window size, soft-cap flag, layer-type mix) — never by model family name.

- A family's pattern shows up as config values, not as code branches. No "if gemma", no "if GDN", no sliding-window bolt-ons.
- Dispatch reads config, not family. One code path serves every architecture; the multi-family gauntlet (op floor ≥3B) is the proof of generality.
- Genuinely separate math (e.g. a delta-net scan) gets its own generic kernel — still parameterised, still config-dispatched, never named after a model family.
- Family-specific defects are fixed in the generic path so every family inherits the fix. A per-family patch is a regression of this principle and gets called in review.

## 2. Deterministic test gauntlet — no number without a gate

The harness is the definition of done. Every change is proven by the gauntlet, not by a smoke run.

- Greedy only. No sampling anywhere in the harness. Same tree + same pinned model = same tokens, always.
- The battery is frozen in git: prompts, scenarios, needle texts, lengths. Never regenerated at run time.
- Correctness gates: validity (finite outputs, no loops, no low-diversity collapse over the long-output window), token identity (a pinned stream every run must match byte-for-byte), and the 10-scenario answer gauntlet (known answers, per-item match rule, every miss reports the actual output).
- Speed gates: prefill and decode measured separately on the fixed workload, with a regression band against the pinned baseline. The llama.cpp parity arm runs the same gauntlet and lands in the same report.
- Manifest on every run: commit, loaded-library MD5s, model MD5s, the dispatched kernel inventory (name + launch count, from a short traced generation), and the driver/runtime environment (ROCm version, kernel driver, firmware, GPU, clock policy). No number without its manifest.
- The manifest is a GATE, not a courtesy: a missing or unparsable kernel inventory or driver block is a FAIL and NO MERGE — there is no status-note fallback (op order 12-07).
- PR evidence on every PR: the report is posted to the PR. A PR without a fresh green evidence run is not merge-ready.

## 3. Gate lock — the gate is immovable

The agents who write the code also write the excuses; the gate exists to keep them in check, so the gate itself must be unforgable.

- The gate definition (battery, scenarios, thresholds, gauntlet list, gate code) is hash-frozen in `harness/gate_lock.json`. Every run re-hashes the gate files; any mismatch = GATE-LOCK FAIL. Moving the goal posts is a detected condition, not a trust assumption.
- A gate change happens ONLY on an operator order, is recorded in `GATE-CHANGELOG.md` with the order that caused it, and is re-locked (hashes regenerated). Pins are re-set for any model the change touches.
- Verdicts are binary: PASS or FAIL per model per gate. A run with any FAIL is a FAIL. No provisional, no "pass with debt", no cherry-picked re-runs — every attempt is archived, failed runs included.
- The manifest is a gate (GATE-M): kernels used + driver block, unparsable = FAIL, NO MERGE.

## 4. Parity deficit columns — the reference is in the report (op order 12-09, permanent)

- Every gauntlet report carries the llama.cpp parity deficit per model, in the run itself: llama prefill | llama decode | ours prefill | ours decode | deficit (our/llama ratio + the number to close). The deficit is the chase target - it is visible in every run, not only in anchor tables.
- The reference is the banked same-GPU table (`harness/pins/llama-anchors-9070xt-1209.json`: llama.cpp f10ff3b, RX 9070 XT -ngl 99, temp 0, prompt_sha d28eebde). It is re-measured ONLY when the build or the device changes (a new provenance line lands with the new bank) - never per run.
- Wrong-configuration numbers are void: the CPU arm (b1-f10ff3b, 9700X -t 8) was VOID-REJECTED off the record (op order 12-09) and never appears in these columns. Every table carries an explicit device line; the device is verified before any number is accepted.
- The MTP reference bank (op order 12-14, permanent): `harness/pins/llama-mtp-anchors-9070xt-1214.json` carries the llama.cpp MTP (draft-mtp) same-GPU numbers per MTP-capable model (initially Qwen3.5-4B: AR + k=1/2/3, with the draft acceptance per k). Every gauntlet report carries the GATE-PARITY-MTP line per MTP-capable model: our decode (no MTP) vs the llama AR decode + vs the llama MTP k=max (the ratio + the tok/s to close) + the llama MTP acceptance per k. Same re-measure rule (only on build or device change), same void-CPU rule (the 12-14 CPU-build incident: a CPU number banked as the GPU reference, caught by the op, voided and deleted from all logs). The MTP section is reference data - it does not change the gate1/2/3 verdicts.
