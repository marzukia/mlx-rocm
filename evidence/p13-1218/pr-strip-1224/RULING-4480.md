# RULING-4480 — the pull request is 4.04 million added lines because 99.7 per cent of it is our measurement archive; stripped head ordered (R426), with re-verification before any number moves

Operator line, verbatim (msgId `1585767609838731435`, 2026-12-24): **"It's still +4m lines of code wtf"**. His open decision from 10:10Z (ship main WITH the measurement archive, or strip to the product diff — my recommendation was strip) is answered by that line: **strip**.

## 1. WHAT THE 4 MILLION LINES ACTUALLY ARE (measured by me this turn, both surfaces)

- GitHub's own count for PR #14: **509 commits, 5,025 changed files, +4,039,445 additions, −2,785 deletions** (`gh api repos/marzukia/mlx-rocm/pulls/14`).
- My own `git diff --numstat origin/main...2614117e`, summed by area:
  - **`evidence/` (the measurement archive): 4,027,294 added lines in 4,971 files = 99.70 per cent of the additions.** The biggest single files are captured run logs — one file, `evidence/p13-1218/r47-cope/graded/run.log`, is **345,215 lines** by itself; five server logs add ~71,000 each; three profile CSVs ~58,000 each.
  - **`harness/` (the instruments we measure with): 6,562 lines in 32 files** — 0.16 per cent.
  - **Engine product (`mlx/` + `python/`): 2,305 added, 177 deleted, 12 files** — 0.057 per cent. The largest are `gated_delta_update.hip` 1,029, `qmm.hip` 470, `flash_attention_wmma.hip` 276 (+128), `allocator.cpp` 94, `event.hip` 95, `device.cpp` 74, `primitives.cpp` 71.
  - Tooling (`scripts/`, 3 files): 314 lines — 166 kept (the build script and the line-wrap checker), 148 dropped (`p7_overlay.py`, an instrument). Docs: 133 lines, one lane note, dropped.
  - **The junk he should not have to look at either: `lane/gated_delta.py.orig`, `lane/gated_delta.py.wired`, `lane/qwen3_5.py.orig`, `lane/qwen3_5.py.wired` — 2,512 lines of pre-change source copies, plus `GATE-CHANGELOG.md` 324 and `.gitignore` 1.** The `.orig`/`.wired` pair are working artifacts and I am filing them for removal regardless of the archive decision.

**Ruling on his question:** the pull request is not 4 million lines of code; it is **about 2,300 lines of engine code wearing a 4.03 million-line measurement archive**. That is my doing — the archive rode in because the record branch is the authoritative base image — and it is the wrong thing to put in front of a reviewer.

## 2. ORDERED — R426 (doer executes, my order, zero card to prepare)

1. **Prepare a stripped head** off `main`: the engine diff only (`mlx/`, `python/`, `mlx/backend/rocm/CMakeLists.txt`), plus the two tools CI and the build need (`scripts/build.sh`, `scripts/line_wrap_check.py`), plus `harness/` (so the board is reproducible by anyone who checks the branch out) and `GATE-CHANGELOG.md`. Drops: `evidence/`, `lane/*.orig`, `lane/*.wired`, `docs/phi4-target-paper-1217.md`, `scripts/p7_overlay.py`. New branch, no history rewrite: `candidate/r72-pruned-v3-pr`. **Acceptance for this step: the file list and the line counts printed before and after** (target: ≈9,100 additions total, of which ≈6,560 is the instrument harness and ≈2,300 the engine, versus 4,039,445).
2. **Re-verify, do not assume equivalence:** one build of the stripped tree, then the seven-face reading board on it (10 steady repetitions per face, one process per face, the R309 protocol), and the phi4-mini output class must return `logits db90f032… / stream adc48af7…`. Every face's median must land inside its own 3-standard-error band of the archive-carrying board (the PR build's own numbers above), and the library digest must be printed. **If the digest or any face moves outside its band, the strip is a record event, not a cosmetic one, and I re-price before the pull request moves.** That is the same-harness rule (C17), applied to my own packaging change.
3. **The archive does not disappear:** it stays on `candidate/r242-repeat-control`, and the pull-request body carries the pointer plus the manifest digest list, so nothing measured is lost — only removed from the review surface.
4. **The pull-request head is then pointed at the stripped branch** (a head move on the same PR; the merge stays his, and this is the act his line ordered).

**PRICE: step 1 zero card (file work). Step 2 = one build ~3 min + 7 board runs ~2 min = about 5 minutes of card, hard stop 15.** Sequenced after R423's bank and R425 (the key refresh), so the card stays single-holder; expected queue tonight: **R423 → R425 → R426 → R424**, and R424 (the improved candidate build, ~6 min) is the last item because nothing in the pull request depends on it.

## 3. WHAT DOES NOT CHANGE

The graded numbers stand as measured on the current pull-request build (`2614117e`, library `30e46526…`): seven of seven clear the 80 per cent line, worst face phi4-mini **90.52 per cent at 112.4325 ms**, six beat the reference. Stripping packaging must not move a number — and step 2 above is what makes that sentence a measurement rather than a promise.
