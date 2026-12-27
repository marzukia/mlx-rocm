# lpxprinta1 manifest (md5; the manifest itself is excluded from verification)
# SCRUB-POST (labelled drift): the tracked .log copies are path-scrubbed (the operator home prefix -> <HOME>; the ROUND 16 ordered prints (1) the venv path and (2) the flag-file path are infrastructure paths, persona-leak class); the raw with paths stays on the box at /tmp/p132b/lpxprinta1 until the maintenance window wipes /tmp. The md5 provenance anchors (the flag file md5 7d57c584, the wheel so md5 7d405d81, the tool md5 95a9be39, the mlx dist version) are path-independent and unchanged.
# ATTEMPT RECORD: (7) the dot export ran AFTER mx.eval -> the exported graph is EMPTY (33 bytes, digraph with rank=source only) -> the dot histogram is VOID, the export-before-eval order is the fix (the r14 CAP class exports before eval). phi4-mini REF arm rc=1: [malloc_async] HBM full at the warmup identity_run (the 14.5 GB class, machine time, no REF wall in this session).
e5d32f314fcbc16ecf9e42ea4550e92b  lpxprint_llama31-8b_FIX.log
68c325dc2edb7141aa83c260954c9753  lpxprint_llama31-8b_REF.log
48c1c420a0643d128adf9883d2f4fd36  lpxprint_phi4-mini_FIX.log
2489f628895ed7c7eb71831e165483f7  lpxprint_phi4-mini_REF.log
24e2183b5e98853bbc7e08b4b4b6a5cb  prefill_llama31-8b_FIX.dot
24e2183b5e98853bbc7e08b4b4b6a5cb  prefill_llama31-8b_REF.dot
24e2183b5e98853bbc7e08b4b4b6a5cb  prefill_phi4-mini_FIX.dot
24e2183b5e98853bbc7e08b4b4b6a5cb  prefill_phi4-mini_REF.dot
3e51439af9464fb49f4eabd6f1b552c6  session.log
