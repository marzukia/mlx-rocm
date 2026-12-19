# cope-1219z — read-only judgement audit, gatekeeper rulings, P13.2b LPX (lpxa1 / lpxprinta1)

VERDICT: BROKEN

Six claims re-derive clean from the artifacts (A1, A2 at hash level, A3, A8 at pointer level, A9, and the direction of A4). Four load-bearing assertions are contradicted by the source I read: the FLOPs figure under A5 (10x low, and the ratio it feeds runs the wrong way), the exhaustiveness and the 3 ms threshold under A10, the causal pairing under A7, and the two-session corroboration plus the 0.4% ruler under A6. A4's stated reason does not support A4's stated handling, and A4 (void that session's whole timing column) contradicts A6 (which keeps that session's decode pair).

## Provenance (my own reads, before any claim)

- The named tip does not hold. `git rev-parse origin/gdn-fused` = `8ee236e`; `e10c7f6` is its parent. The tip moved after the framing was written, and the move is itself about one of the claims below (A8): `8ee236e` publishes the signed KVSET row. Everything in this card is read at `e10c7f6` (the audited state) and re-checked at `8ee236e` where the two differ.
- Worktree HEAD at arrival was `84ad05a` (an ancestor of `e10c7f6`, the 12-18 card commit); it does not contain the lpx/r11-r15 banks. I read the audited state out of the object store and out of a throwaway worktree, and filed this card on `cope/1219z` from `e10c7f6`.
- Speed numbers in this card carry their source line and their denominator. Ratios are named against the arm they divide.

## A1 — the option is live (flag read at call time, shape differs)

Source: `evidence/p13-1218/lpxprinta1/lpxprint_phi4-mini_REF.log:7` (`flag_env=<absent>`), `:12-13` (`B-LPXDBG-CALL flag=0 hidden_shape=(1, 978, 3072)` / `B-LPXDBG-RETURN flag=0 out_shape=(1, 978, 200064)`), `:148` (the shape print); `lpxprint_phi4-mini_FIX.log:7` (`flag_env=1`), `:12-13` (`flag=1` in, `(1, 1, 200064)` out), `:149`. The same file in both arms: `REF:4` and `FIX:4` carry flag-file md5 `7d57c584…`, `:5` site-packages modules = 0, `:6` flag-string count = 2.

My arithmetic: `(1,978,200064)` = 195,662,592 elements vs `(1,1,200064)` = 200,064 → 978x rows removed. llama31 pair on the same prints (`lpxprint_llama31-8b_REF.log:14-15`, `:246` = `(1, 1022, 128256)`; `…_FIX.log:14-15`, `:246` = `(1, 1, 128256)`).

Stronger than the claim, and this is the part the claim misses: the option is live on the **timed** path, not only on the shape probe (`lpxprint.py:98` is the probe; the timed legs feed the chunked prompt forward at `(1, P-1, K)`). phi4 REF returns `(1, 977, 200064)` for that call (`lpxprint_phi4-mini_REF.log:150-151`), phi4 FIX returns `(1, 1, 200064)` (`lpxprint_phi4-mini_FIX.log:1758-1759`). Call-shape histogram I counted per arm (both faces): 1 x `(1,P)`, 15 x `(1,P-1)`, 48 x `(1,1)` in REF and the same 15/48 counts in FIX.

Finding: HELD, independently verified, and the wiring proof holds on the arm that carries the wall.

## A2 — output content unchanged by the option

Source, per arm and per leg (all six hash cells that exist):

| face / leg | lpxprinta1 | lpxa1 | equal |
|---|---|---|---|
| phi4 prefill | `lpxprint_phi4-mini_FIX.log:693` `3cb65cad26f0a517` x3 | REF `lpx_phi4-mini.log:514`, FIX `:2393` same | yes |
| phi4 decode | `lpxprint_phi4-mini_FIX.log:2157` `f615b071b8926fe8` | REF `lpx_phi4-mini.log:1891`, FIX `:3770` same | yes |
| llama31 prefill | REF `…_REF.log:1166`, FIX `…_FIX.log:1166` `6ae9e4d22c4670b9` x3 | REF `lpx_llama31-8b.log:890`, FIX `:4179` same | yes |
| llama31 decode | REF `…_REF.log:3664`, FIX `…_FIX.log:3664` `cdf16f3eb80dcb59` | REF `lpx_llama31-8b.log:3301`, FIX `:6590` same | yes |
| phi4 REF (both legs) | no hash printed (rc=1, see A3) | — | n/a |

`lpxa1/session.log` prints the pair gate itself as `match=True` on both legs for both faces (`lpx_phi4-mini.log:3771`, `lpx_llama31-8b.log:6591`). 6 of 6 arm-leg cells match, 0 mismatch, 1 cell has no data.

What the hash actually is: `sha_stream` hashes the printed token ids (`lpxprint.py:54-55`; `lpx_battery.py:45`). The prefill leg hashes `identity_run(…, 1)` = **one token** (`lpxprint.py:118`, `harness/run.py:252-257`); the decode leg hashes `[int(t2)]` = **one token** (`lpxprint.py:133-134, 145`; `lpx_battery.py:67, 76`). So each cell is a hash of a single decimal id: ~9 bits of discrimination, and it proves only that the argmax at the surviving position is the same. The claim as written ("output content is unchanged by the option") is broader than any artifact: the option deletes 977 of 978 output rows, and nowhere in the tree is the surviving row's logits content hashed — the bit-identity of that row is asserted in prose (`harness/f32_logits.py:28-31`) and never measured.

Finding: HELD on hash equality (recomputed from the raws). The generalization is over-stated: the content gate is one token per arm per leg, and phi4 face has no REF-side content datum in this session at all.

## A3 — the reference arm died on an allocation, printed no timing

Source: `lpxprinta1/session.log:5` `LPXPRINT-ARM phi4-mini REF rc=1`. `lpxprint_phi4-mini_REF.log:191-193` (`HSA exception: MemoryRegion::BlockAllocator::alloc failed.` x3), `:194-204` the traceback: `lpxprint.py:114` → `harness/run.py:257` → `mlx_lm/generate.py:461` (`mx.eval([c.state for c in prompt_cache])`) → `RuntimeError: [malloc_async] Unable to allocate 50331648 bytes (HBM full after cache reclaim)`, `:205-206` the allocator stats. No `B-LPXPRINT-PREFILL` and no `B-LPXPRINT-DECODE` line exists in that file (it ends at `:206`).

Two corrections to the framing:
- The failed request is 50,331,648 B = 48 MiB = 4096 x 3072 x 4 (a cache-shaped array), not the logits array. The 783 MB logits allocation had already **succeeded** at `:148` before the death.
- The death is in the **warmup**, which the tool marks unmeasured (`lpxprint.py:114`, comment `# the warmup, unmeasured`), so the arm produced no timing at all rather than a lost measured run.
- The descriptor "the face under the operator's floor" has no referent I can find in the tracked tree. "floor" in this repo means the instrument per-call floor (`r11a3/session.log:48`) or the paired-gap rule of 0.4% (`GATE-CHANGELOG.md:55`). Neither is a property of a face.

Finding: HELD on the three checkable facts (rc non-zero, allocation failure, no timing). The label attached to the face is not defined by the record.
