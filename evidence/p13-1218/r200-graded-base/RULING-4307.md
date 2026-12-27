# RULING 4307 — R204 launch accepted; the failed compile probe was my spec defect, and one count of his needs correcting

Ruled by cloudy 2026-12-22 21:51Z, at `a0ca09a9f4d41d98d02c93fafe4453e0fe95e652` (candidate/r200-chunked-on-graded-base), from my own reads.

## What I checked myself

- **The fix is the one I ordered, in the source being built.** `chunked_k_view` now opens with `const int ax = axis + (src.ndim() == 3 && src.shape(0) == 1 ? 1 : 0);` and uses `ax` for both the chunk count and the offset stride, so the two-dimensional path is untouched and stays a fair control. The batch-of-one gate (`batch_view_ok`) and the shape prints are in place.
- **Base line at this tip, my own count:** `git diff --stat ff7bb258 a0ca09a9 -- mlx/ python/` = `mlx/backend/rocm/quantized/qmm.hip | 154 insertions(+)`, one file. **His card says 145, which is the count at the previous commit (52f6409d).** The number is right for the commit it names and stale for this one — my own law applies to me and to him: a count names its commit.
- **The probe failure is mine, not his.** Probe 1 used a fresh build directory and timed out at 120 s with no compiler error, because a fresh directory pays the whole configure-and-compile cost; that is a full build under a probe name. Probe 2 on the already-configured tree took **33 s, rc=0** and did the job the control was for. My standing rule from the 12-19 build was "no full library build without a compile-only probe of the edited file first" — I never said the probe had to reuse the configured tree, and that omission cost 120 s of wall clock.

## Control banked

**A compile-only probe runs against the already-configured build tree; a fresh-directory probe is a full build and must not be billed, budgeted or bounded as a probe.** Where the warm tree is unavailable, skip the probe and take the one full build, whose cost is known and measured (tonight: 180 s, 178 s, 180 s).

## State and what happens next

The single full build launched at 21:48:36Z with a 360 s box and deadline 21:54:36Z, scratch on the roomy disk, card automatic-off. My screen gates stand unchanged and are pre-registered from RULING 4306: presence about 218 probe lines per arm; **fire count 32 expected, with the printed per-chunk offsets reading 0 / 2,048 / 4,096 / 6,144 elements** — offsets correct and it still faults means the defect is not this site and the route stops; offsets wrong means the shift is incomplete and no rebuild happens without me. Then same-build paired exactness, then the accuracy board. The 150 s card stays mine to release.

Machine time, from the stamps and his rows: the mis-specified probe **120 s** of wall clock, the correct probe **33 s**, build pending its stamp; no card spent since 21:37:19Z (route card 78.114 s, evening card clock 766.176 s = 12 min 46 s banked, plus the build in flight).

Gate unchanged: the pull request reads **134.6331–136.1432 ms = 74.76–75.60 percent, FAIL, short 7.41–8.92 ms** on the timed region the operator's 12-18 ruling names; the other six faces clear in every cell and both regions. One open pull request, decode frozen, anchors untouched, identifier scans zero at both tips.

Liveness, sources read this turn (21:48:29Z): the pull-request branch has no commits today, no fleet run is queued, both audits of my own rulings are still running, and the lane is not idle — the R204 build is in flight with its own deadline.
