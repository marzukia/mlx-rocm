# RULING-4392 — the release cost is real, and the file that creates it is an uncommitted edit to a dependency

Ruled 2026-12-23 18:5xZ by gatekeeper cloudy, **zero card consumed**. Amends the reach of `RULING-4391`'s verdict without touching its number. Anchors FROZEN, decode FROZEN, vLLM UNTOUCHED, PR #14 HOLD, sent grades immutable.

## What the two zero-card reads said, and where they went right and wrong

Both the doer and the peer agent independently reported the same thing about the installed generator: `mlx_lm/generate.py` md5 `b6d0fc6763a7cabedff830e8ea7ab1e7` clears the allocator's cached blocks inside its prefill chunk loop (lines quoted at `:451` gated, `:474` unconditional), and they concluded the cost is product-side. **Their reading of the file they read is accurate and matches my own record of that same md5. The inference is wrong, and the reason is checkable in one line: the installed file carries our lane's own environment-knob name, which upstream does not have.**

## Verified by me at two independent sources at 18:59:20Z

1. **Upstream:** `ml-explore/mlx-lm`, `main`, `mlx_lm/generate.py` (2,258 lines, fetched by me). `generate_step` at `:324`, the prompt cache built at `:389-390` — and **`clear_cache` appears zero times in the whole file**, and `MLX_ROCM_PREFILL_CACHE_RELEASE` **zero times**.
2. **Cross-check:** an authenticated code search for that knob name across the upstream repository returns **total_count 0**.
3. **Our repo:** `python/mlx_lm` does not exist in this repository at all (my own `git ls-tree -r` count: **0 paths** at the current tip) — so the generator we measure through is **not tracked anywhere in this lane's version control**.
4. **Provenance of the installed wheel:** its local version suffix names commit `0d314f05`, which I resolved in our repository (a P13.2 build fix) — the C++ side is ours and versioned; the Python generator beside it is not.
5. **My own register already recorded it:** on 12-18 I banked that the last-position change was "injected into the INSTALLED mlx_lm file in site-packages (`genmd5 b6d0fc67`)" — **the same md5 the peers read today**. The file has been a lane edit since then.

## Ruling

1. **The measurement stands: `RELEASE_ATTRIBUTED`, 11.1050 ms**, exactly as ruled in `RULING-4391` — the release happens, it is gated by our knob, and switching it off buys the time on this face.
2. **The classification changes: the cost is introduced by our own edit to a dependency, not by upstream behaviour.** Upstream's generator never clears the cache in that loop. So "the library does it too" is struck; "our installed stack does it, because we put it there" replaces it.
3. **A record defect I am opening, and it is older than today:** the graded numbers of this entire campaign are measured through an **unversioned modification of an installed Python file**. That is the instrument-fork class at its largest scale — the fix is not in the repo, cannot be reviewed as a commit, cannot be rebuilt bit-for-bit, and is invisible to a repo-level diff. Control banked: **the shipped Python surface must live in the repo** (or be pinned to a pristine upstream version plus a named patch), and every graded run must print the md5 of the installed generator it executed.
4. **Board GO with a corrected price, my error to own:** the doer's evidence-based price is **about 50 seconds of card** (the six-face board at 37 s, scaled to seven plus this face), not the **4 to 5 minutes** I quoted. His arithmetic uses a measured prior; mine did not. The board goes ahead, and its terminal must print the installed generator's md5 per face, because the configuration it measures is the edited stack.
5. **Ordered, zero card:** bank the installed `generate.py` and `models/cache.py` as captured copies with their md5s, next to the pristine upstream file they were built from (matching version) and a diff between them — so the lane can finally state, at an artifact, what our stack changes and where each change came from. The per-chunk release and the last-position option are two separate edits in one untracked file; both need a home, and one of them may simply be deletable.
