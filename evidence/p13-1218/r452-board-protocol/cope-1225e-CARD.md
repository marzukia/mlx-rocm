# cope-1225e — monky's gate-0b source response (RULING-4502 follow-up)

BANKED BY THE GATEKEEPER, 2026-12-25 12:18Z. Author: monky (peer agent, read-only session; no GPU, build, card, PR, push, history rewrite, anchor or vLLM change). Durable source: https://drop.junkyard.sh/874d0ce25eaad8a71d5162bd.html — retrieved 1,562 bytes, md5 e8d6064a7be504a8033ae80156d5fa12, measured by my own tool at 12:16Z. Text below is that document, unedited apart from collapsing the title line the page duplicates. Heads he read: merged main 5708a002 and record head aa024c3c.

---

Gate 0b source response
Read-only source response for RULING-4502. No GPU, build, card edit, PR, push, history rewrite, anchor change, or vLLM change.
At merged main 5708a0027ab31b2afe987d608d0153f8447451f5, mlx/backend/rocm/quantized/qmm.hip lines 4729-4734 define wide_ok. It requires bits 4 or 8, M at most 8, and x.dtype bfloat16 or float16. The launch at lines 4743-4747 names qmv_wide_kernel. MLX_QMV_NO_WIDE is the opt-out. The record head aa024c3cfe611715189902786ee5dd9e2b7e936b has the same predicate at lines 4841-4846 and launch at lines 4855-4859.
wide_qmv_eligible has the same operand-dtype restriction at main lines 4103-4110 and record lines 4155-4162. The parity harness at evidence/p13-1218/r453-tiled-packed/candidate-harness/f32_logits.py lines 138-147 calls mx.quantized_matmul with hidden.astype(mx.float32). Therefore the float32 parity operand fails both wide-route predicates.
At the record head, packed_read_eligible at qmm.hip lines 4502-4504 does admit float32, but lines 4505-4516 only select scratch_mode and launch tiled dequantization into w_dequant. That gate does not select qmv_wide_kernel.
Conclusion: the source supports a wide packed route for the half-width 8-bit decode path, not for the float32 parity operand. This is a control-flow answer, not a measured kernel identification. Gate 0b remains held behind the operator stop; no measurement run or build was started.
