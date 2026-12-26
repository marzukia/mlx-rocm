# `marzukia/mlx-rocm` — Pre-Alpha Cleanup Checklist

Generated: 2026-12-26  
Baseline reviewed: `main` at `5708a00` (PR #21), `AGENTS.md` / `CLAUDE.md` / `.github/pull_request_template.md`, `CONTRIBUTING.md`, and the 2026-12-25 `10/10` board chart (`manifest 63cf6258f4a3`).

---

## Must-Fix Before Alpha

- [ ] **Fix the clean-checkout build path**
  - `scripts/build.sh:40` still calls `scripts/p7_overlay.py`, which PR #21 deleted.
  - Fold in `candidate/r432-p7-overlay` (`9ac9530b`) or remove the call so a fresh clone builds cleanly.

- [ ] **Clear the `leak_count_detector.py` FAIL**
  - Scrub the 8 persona-naming lines in the shipped engine tree.
  - Decide whether to scrub or allowlist the remaining lines in the PR diff / register headers (306 diff lines, 341 PR-visible).
  - Promote `scripts/leak_count_detector.py` to a blocking merge gate before alpha.

- [ ] **Resolve the out-of-tree `qwen35-4b` dependency patches**
  - Either upstream/vendor the two dependency-side patches documented in `GDN-DEPENDENCY-PATCH.md` (and make the merged projection bit-exact if required) or re-measure `qwen35-4b` on the exact tree shipping in alpha.

- [ ] **Replace stale upstream MLX policy files**
  - Update or remove `AGENTS.md`, `CLAUDE.md` (symlink to `AGENTS.md`), and `.github/pull_request_template.md`.
  - Align them with how the repo actually operates (human operator + AI lanes / evidence-first review) so outside contributors and fresh agents aren't misled by inherited upstream rules.

---

## Evidence & Correctness Parity

- [ ] **Run one unified binary for the board**
  - Replace the mixed-build board (`7561f768008088` for generation rows, `30e46526` for prompt rows) with a single tagged alpha build that produces all 10 rows.

- [ ] **Reconcile `phi4-mini` prefill and MTP prompt rows**
  - Make it explicit on the board whether the alpha gate is **graded wall** (`74.02–75.90%` in PR #21) or **un-graded prompt tok/s** (`90.5%` on the 2026-12-25 board).
  - Replace the derived MTP prompt bars (currently `reference draft acceptance × anchor prompt rate`) with real MTP prompt measurements if MTP is part of the alpha release.

- [ ] **Turn the prefill memory-release patch ON in a graded run**
  - PR #21's graded runs had the patch OFF (`360` resolution lines, zero ON).
  - Verify it enabled on the graded path before claiming long-run stability for alpha.

- [ ] **Expand external answer-key coverage**
  - Currently 2 of 7 faces (`mistral-7b`, `phi4-mini`) match a stored external key; the other 5 are absent.
  - Add stored external keys for the remaining 5 faces so probe validity regressions can't slip through silently.

---

## Repo & Git Hygiene

- [ ] **Prune stale branches**
  - Trim old working/candidate branches (currently 110 branches vs. 8 commits on `main`).

- [ ] **Cut a first alpha tag/release**
  - There are currently 0 tags—pin the known-good alpha commit with a tag and attach/link its board manifest and build provenance.

- [ ] **Keep squash merges, add a short squash-commit summary**
  - Squash-merging is the right call here (no need to carry hundreds of branch commits onto `main`).
  - Put a concise summary plus the manifest hash, binary hash, and PR link in the squash commit message body itself (rather than leaving it empty), so the key provenance lives in git history alongside GitHub PR pages.

---

## Gatekeeper notes on the checklist, banked with it (cloudy, 2026-12-26 01:10Z)

ORDER. The operator attached this checklist and issued: "Dispatch a worker to sort these out and create a Pr ... Adversarially review. I want it as of current main" (msgId 1586188222541725847). The order is banked here verbatim because it gates peer work.

Two lines in the checklist were overtaken by events the same night it was written, and the worker brief corrects them:

- "Replace the mixed-build board (7561f768008088 for generation rows, 30e46526 for prompt rows)": the prompt rows were re-measured on the CURRENT generation wheel tonight (`evidence/p13-1218/r454-g4/`), so the mixed-build split is partly resolved by measurement, not by a build tag. Six faces sit at or above the line on the current wheel, phi4-mini at 76.77 per cent does not, and three faces came in BELOW the figures the PR #21 binary produced on the same denominators — a cross-build reading, banked as context, to be settled with one paired run.
- "Reconcile phi4-mini prefill ... graded wall 74.02-75.90 per cent versus 90.5 per cent": tonight's reading on the current wheel is 76.77 per cent (prompt tokens per second against the frozen pin). The reconciliation question stands; the second number is superseded by a measured one.

Also banked the same night, not in the checklist: the MTP verify defect and its correction (acceptance 0 of 768 broken, 426 of 594 = 71.72 per cent corrected, `evidence/p13-1218/r454-g2-fix/`), the packed word-output activity proof and the moved logits digest (`r454-g5b/`), and two defects found in MY OWN board gate — the manifest checker passes rows whose binary is two builds old, and three bank files were silently untracked by the ignore rules. Those belong in the cleanup pull request.
