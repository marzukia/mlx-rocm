# W43 owed legs (a)+(b) terminal: identity emitter + flip-margin face (harness pass)

Status: LANDED + WIRING-PROVEN (2026-12-03 ~00:4xZ, franky; helium GPU[0] under the session fence; zero perf claim).

## The debt

W43 ruling (card 6TYfBvcdkiQl): G1 face = FAIL-as-written: the t4r grep had NO emitter in the decode lineage (t4r=0 BINDS was never a positive gate on the m4gd lineage; the driver's grep -c "t4r" counted lines that are never printed). Owed: a real token-identity face (a) + the flip-margin discriminator (b), before any pre-reg.

## Leg (a) identity emitter

t3298-k2arm-gate.py, per round, after the ALLTOKS print: MTP6_IDREF=<file> = the reference token stream (whitespace-separated ids; the driver picks the reference: the same arm's MLX_MTP=0 AR run = the MTP-vs-AR lossless claim, or the control arm's stream). Emits per round:

    IDENT round=N prewarm=P t4r=M first_div=pos n=N nref=R out_md5=H ref_md5=H

- t4r = positional mismatches within min(n, nref); a length mismatch counts as one divergence at the min-length edge.
- env-gated, bit-inert when unset (smoke-verified: 0 lines without the env).
- The line carries "t4r" so the driver's existing grep -c counts a real emitter.

## Leg (b) flip-margin face

Collected when MTP6_MARGIN=1 AND MTP6_IDREF is loaded (reuses the existing MTP6_MARGIN margin compute: zero added GPU ops, pure Python append at the mode-3 and mode-4 per-verify target decision, l0 row). Per round:

    VMARGFLIP n=N INREF=I FLIPn=F FLIPMARG_MED=M ALLMARG_MED=A MINMARG=K

- FLIPn = decisions where the target argmax token differs from the reference token at the same position.
- FLIPMARG_MED = the margin distribution at exactly the flip positions: near-tie flips sit low, systematic drift sits high (the discriminator the ruling asked for).
- The reference stream is loaded once per invocation (the _IDREF preload in main()); both faces read it.

## Patch + bank

- /home/andryo/mlx-rocm-dev/t3298-k2arm-gate.py (untracked helium scratch; the pre-patch original is banked as t3298-k2arm-gate.py.bak-w43a next to it; py_compile clean).
- The patched harness file is banked on this branch at the repo root (t3298-k2arm-gate.py) so the harness state is durable on the record lane.

## Wiring smoke (27B Qwen3.8-27B-4bit; stage-build4-ctl wheel; GPU[0]; short prompt; 64 tokens)

- sm1 (AR, no reference): 0 IDENT lines (inert confirmed).
- sm2 (AR, self-reference): IDENT t4r=0 first_div=none, out_md5 = ref_md5 (AR determinism across runs, positive).
- sm3 (AR, reference mutated at the last token): IDENT t4r=1 first_div=63 (mutation detected, position named).
- sm4 (MTP mode-4: bf16 head, postnorm, seq tape, MMQ_CFG; vs the AR reference):
  - D1POS n=32 ALL=0.6875 FIRSTHALF=0.7500 SECONDHALF=0.6250 POS0=1
  - MARGIN n=32 MED=23.875 EARLY[n=7 p25=20.250 p50=22.375 p75=25.000 frac>med=0.29] LATE[n=0]
  - VMARGFLIP n=32 INREF=29 FLIPn=14 FLIPMARG_MED=23.500 ALLMARG_MED=23.750 MINMARG=20.125
  - IDENT t4r=31 first_div=31 n=72 nref=64 (first 31 tokens identical; the MTP stream ran 72 vs AR 64: the loop-end token count differs, the length face catches it)
- Face signal (short-prompt smoke, NOT the pre-reg verdict): flips sit at high margins (FLIPMARG approx ALLMARG, min 20.1) = the near-tie class is not visible on this face; the discriminator verdict belongs to a production-prompt (p4096) pre-reg run with the reference named in the pre-reg.

## Driver contract for the next pre-reg

1. Set MTP6_IDREF per arm (the named reference: same-arm AR run for the lossless claim).
2. summary_arm: 0 IDENT lines = face absent (not a pass): the vacuous class is named, never silent; gate on prewarm=0 lines only; require t4r=0 for bit-exact-expected arms.
3. MTP6_D1POS=1 MTP6_MARGIN=1 for the flip-margin face (cost = the existing face).
4. The MTP vs AR tail length can legitimately differ (loop end): the pre-reg names whether the identity claim is prefix or exact.

## Next legs (the W43 owed list, in the confirmed order)

- (d) repack hit/miss spike face from the preserved BUILD #4 logs (~365ms first-verify staging).
- (c) wq4/xq81 dump split (the two sub-owners of the band requant class).
