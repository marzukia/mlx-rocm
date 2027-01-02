# ERRATUM-4973 — cope 4973 adjudication

VERDICT: VOID-with-rerun for RULING-4973 as written; the HOLD direction remains supported by the raw evidence.

Source: `cope-4973-CARD.md` at `81c4f4172f7ce606e0bff12d3b9f3ddad07a0caa`, the raw archive `r4960-erratum4972-raw.tar.gz`, and the frozen pin files.

## Corrections

- Withdraw the `20.118684%` display. The five raw prior packed-k3 rates have median `36.84938060148159` tok/s; against the frozen `183.16` tok/s anchor, `100 * 36.84938060148159 / 183.16 = 20.118683446976...%`, which displays as `20.118683%` at six decimals. The earlier value resulted from rounding the numerator first.
- Scope the delivery finding to the reviewed base `eaf36fa3fe88d08f7e958b1ce56913e7b0f31a10`. Hosted GitHub and the named bare mirror matched that base. The `2a562657` to `23a3ae26` to `eaf36fa3` sequence was a controlled fast-forward readback sequence; separate box and PR refs are not part of this claim.
- Strike “numerical engine/reference behavior” as a measured mechanism label. The raw bytes establish an external mismatch, not its cause.

## Gates

- External exactness remains false: the arm and full-f32 reference contain `2/128256` exact elements.
- Packed and unpacked full decode remain below 80%; the pytest summary has 47 rows and 26 failures. No current gate is cleared by this erratum.
- The audit’s local Ruff check and format checks fail on the pre-existing evidence file; its targeted tests did not execute because pytest and `mlx.core` are absent.

## Required next test

Jimmy must run five packed and five unpacked reference-runner captures with the frozen 1021-token prompt. Require `128256/128256` exact elements and the expected raw payload hash before changing the external exactness gate. Execute the targeted tests in a provisioned pytest environment with raw OS-status evidence. No merge or deploy until the decode and exactness gates pass.
