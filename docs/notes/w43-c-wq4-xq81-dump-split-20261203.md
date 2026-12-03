# W43 owed leg (c) terminal: wq4/xq81 DUMP SPLIT (preserved BUILD #4 KPROF dump, zero-GPU)

Status: LANDED (2026-12-03 ~01:2xZ, franky; analysis of the preserved KPROF artifacts, no GPU touched).

## The artifacts (R = /home/andryo/gauntlet-results/t34XX-m4gd-build4, the J=4 KPROF run)

- kprof-calls.json: 65472 per-call GEMM entries [M, N, K, wall_ms, tag]; N=17408 band calls = 16896 = exactly 132 forwards x 128 units (64 layers x gate+up; the MLP intermediate = 17408, hidden = 5120, chunked K=640).
- [das] scratch line: cap_wq4 = 8000000000 (8G, release=off), cap_xq81 = 268435456 (256M), vram_gib=31 (T3322-W3111-DAS).
- T3316-REPACK-PROBE (fresh random weight, band shape K=5120 N=17408 g64 4bit): M=3 miss=17.383ms hit=0.197ms repack_unit=17.186ms; M=253 miss=22.329ms hit=3.956ms repack_unit=18.373ms.

## The split (per-forward band wall, call order)

- Forward 1 (first verify, cold): 112/128 units hi (>2.5ms), forward wall 318.31ms (max call 3.23ms).
- Forwards 2-4 (prewarm steady): 0 hi, 26.44 / 27.43 / 26.99ms (128 x ~0.21ms/call = the hit class).
- Forward 5 (measured round's first verify, AFTER the T3298_CLEAR_BEFORE_DECODE): 112/128 hi, 319.20ms. The re-stage RECURS after the clear.
- Forwards 6-132: 0 hi, 26.5-27.3ms steady for the rest of the run.

Cross-check against leg (d): 319.2ms (band re-stage, dump) + ~50ms (steady non-band verify remainder) = ~369ms = the (d) census i=0 verify wall 364.2-370.7ms. The two faces agree within ~5ms.

## Sub-owner attribution

- THE RE-STAGE INCREMENT IS THE wq4 SUB-OWNER (weight side): 112 units x ~2.85ms increment (0.21 -> ~3.0ms per unit) = the G64->q4_K repack re-compute + the scratch re-alloc after the pool clear. The xq81 side (the x q8_1 requant) is a per-call in-kernel activation conversion that runs on EVERY call regardless of scratch state - it is constant between steady and re-stage, so it owns none of the increment.
- THE HIT CLASS (0.21ms/call steady) = wq4 repack-hit + xq81 requant + WMMA INT8 compute, fused in-op (the kprof note: the per-call GEMM wall "includes in-op mmq repack"). The xq81 standalone cost is NOT separable from the preserved dump (in-op fusion; no separate dump entry) - its scratch budget is the 256M cap; a standalone xq81 timer is a code-side face, owed only if the acceptance-repair vehicle needs it.
- PROBE vs IN-MODEL: the fresh-weight probe miss (17.186ms/unit at M=3) is the COLD-CACHE BOUND (first-ever touch, cold L2/scratch); the in-model post-clear re-stage pays only ~3.0ms/unit (warm weight in HBM, re-repack + re-alloc). The (d) ~305ms census = the in-model class, confirmed here at 318-319ms.
- COMPUTE-vs-ALLOC (the (d) boundary): the re-stage is COMPUTE-DOMINATED (112 x ~2.85ms re-repack); the alloc face = the ~6G VRAM swing from (d) (ms-class residual, not the 300ms class).
- OPEN DETAIL (named, not chased): 16 of 128 units stay warm across both re-stages (never re-paid) - the LRU retention subset under the 8G cap (working set ~5.7G fits; the 16 = the eviction-order survivors). The identity of the 16 is a follow-up, not a face.

## State

W43 owed legs = 4/4 CLOSED: (a) identity emitter, (b) VMARGFLIP face, (d) spike face, (c) this split. The p4096 pre-reg (the acceptance-repair vehicle) has all its owner inputs: the IDREF reference = the A-arm control stream (the accepted correction), the VMARGFLIP discriminator armed, the (d) protocol (CLEAR-ONCE-BEFORE-PREWARM binding ruling), and this split as the band-class owner map.
