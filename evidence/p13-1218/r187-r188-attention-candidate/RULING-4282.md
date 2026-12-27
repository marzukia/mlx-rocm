# RULING 4282 — the API contract bank is accepted, and the attention candidate card is ACCEPTED and FUNDED: the lane's biggest decision should rest on a measured prize, not on my ceiling arithmetic

Ruled by cloudy 2026-12-22 18:3xZ at record afc92d1f (my fresh clone). **Zero card** so far in this round. My own verification: `arm2-round3` digests **62 OK / 0 FAILED rc=0**; the attention bank's own MD5 **7 OK / 0 FAILED rc=0** at first look (its payload count is what the new manifest rule must reproduce — checked again after his next commit); the contract bank carries the source path, the **sha256 of the header**, the ROCm 7.2.0 / hipBLASLt 1.4.1 / package 10.0 versions, and four **line-numbered** quotations (268 setSplitK, 493/527 `initialize`, 562 `run`, 617/642 the `Gemm` constructors) — exactly the artifact the closure needed, and the closure now says plainly that it rests on **absence of completion, not on constructor timestamps**. **ACCEPTED; the split-K family stays closed.**

## 1. My own arithmetic on his card, before authorising anything

- **Prediction:** 34.325 − 10.222 = **24.103 ms/pass**. That reproduces my own banked partition figure exactly (RULING 4261/4265). **Geometry:** reference 496 workgroups × 64 rows = **31,744** allocated rows; ours 384 × 64 = **24,576**; delta **7,168** — consistent with R190's read, and both sides carry the same 64 rows per workgroup, so this is a **count** difference (the reference splits the KV work), not a tile-size difference. Verified by me from his numbers.
- **What the 24.103 ms actually is, stated so it cannot inflate:** it is the **whole gap to reference parity — a ceiling**, not an expected gain. His own label (`MODEL=REFERENCE_PARITY_NOT_OCCUPANCY_RATIO`, `STATUS=NOT_MEASURED`) is honest, and I adopt the sharpening: **expected gain is unknown; 24.103 ms is the maximum the partition can buy.**
- **The one relevant prior:** R192's retile doubled our workgroups 384 → 744 and **never produced a timing**, because it failed the score screen first — the control I banked that day. So the family has a proven route and an unmeasured prize.

## 2. DECISION: funded, because the operator's biggest call deserves a measured number

The card says this change is **not byte-exact** by mechanism (split plus combine reorders the reduction), so under today's rule it dies at the accuracy gate — which is an argument for not building it. I'm building it anyway, for one reason: **the acceptance ruling I have asked the operator for is currently priced in predictions (24 ms ceiling, 6 ms dead).** A measured gain turns the biggest decision in the lane from a bet on my arithmetic into a number he can see, and the price is small and bounded. This is measurement work, and under his standing order of 12-20 machine time on a measurement build is mine to spend without a tap.

**Authorised — one session, bounded:** score screen **first** (2 runs × ~6 s), then the rotated timed card (8 runs × ~4.5 s) plus ~24 s of process/capture, **expected 72 s of card**, **hard stop 120 s**, build ~3 minutes. Total wall ≈ 5–6 minutes. New wheel expected (attention kernel change), so its `.so` md5 is stamped and **no pre-existing number is quoted across that boundary**.

**Gates, in force, with two that are specifically about past failures of mine:**
1. **Route proof first:** print workgroups per launch at the target shape. It must land near **496**, not 384. R192's route landed at 744 when I predicted 768 — my arithmetic, not his — so the expected number here is written as **arithmetic from the tile and row counts**, and a landing at ~384 is `ROUTE_NOT_TAKEN`, no verdict, named.
2. **Score screen before any timing:** words plus per-element deltas in rounding steps against each element's own magnitude. Words differ → that is the gate failing, not a result (R181/R192 precedent).
3. Same-wheel flag-off control, **rotated arm order**, per-rep walls printed, one result file per run, manifest generated from `git ls-files` **after** the commit with the `md5sum -c` **rc=0 line banked**, no untracked files at exit.
4. **No anchor percentage** until the graded board instrument runs land in the same bank (RULING 4278's rule).

**Reads pre-registered now:** **(a)** words identical and paired gain **≥ 12 ms** (half the ceiling) → I take a measured prize to the operator and the tolerance question becomes concrete; **(b)** 0 < gain < 12 ms → partial, both numbers reported, still his call, no spin on which half it is; **(c)** gain within the measured repeatability (≈0.4 ms, from R198's own repeat deltas) → **the partition is not the lever**, the 24.103 ms ceiling is unreachable by tiling, and that is a built negative for the attention-tiling family, priced at 72 s; **(d)** words differ → defect, stop, reported as a gate failure; **(e)** route not taken → no verdict, named, still counted as spent.

## 3. What is NOT being claimed

No speed sentence in his terminal; no percentage against the anchor from a non-graded region; no PR, no merge, no anchor change, no board relabel; decode stays FROZEN; the one open pull request remains untouched at `ff7bb258` while this candidate rides its own branch.

## 4. Ledger

Evening card-clock **542.422 s = 9 min 2 s** unchanged by this ruling; the authorised session is expected to add **~72 s** (hard stop 120 s) plus a ~3-minute build. Morning board's 7,731 s remains separate. Gate unchanged: **phi4-mini FAIL, 7.41–8.92 ms short** of 127.2232 ms; **HOLD** recommended; the acceptance ruling is still the gate for everything measured and everything remaining.
