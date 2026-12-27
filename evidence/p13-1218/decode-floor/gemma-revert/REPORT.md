# Gemma paired validation, ROUND 2 F3 (RULING-4640)

## config named per arm
- candidate arm: candidate wheel 258678eab6483d3b2f47af7492474aee, MLX_ROCM_PACKED_WORD_OUTPUT=1.
- floor_current arm: floor wheel f199ddcfb7237163a7bcc2d6e83432a1 (0.32.3.dev20261227+86ce8545), wide route ON.
- floor_revert arm: revert wheel b011fbe526268b7ae72b0bd0d8fc4e51 (0.32.3.dev20261227+b4fcf9a7, sha256 d4d295b648591551c223dbc1bcf4d1fbcd2e8264d2646717a6f789bedc061167), the 9b04fa19 qmm.hip hunk reverted (re-add !wide_qmv_eligible to qmm_canonical, drop !qmm_canonical from wide_ok).
- Board protocol: 3 rotated pairs x 5 steady reps (6 reps, cold excluded), per-run files and wheel stamps. 9/9 arms rc=0, 0 failures. Session 2026-12-27T16:55:44Z to 17:12:05Z on the card box.

## result (graded lane ruler; 80 line 86.24)
- candidate: 60.39 lane / 60.50 gen tok/s (56.02% of anchor); cache peak 0; model 5.15 GB.
- floor_current: 15.41 lane / 15.44 gen (14.30%); cache peak 8.79 GB; model 5.15 GB.
- floor_revert: 60.31 lane / 60.43 gen (55.95%); cache peak 0; model 5.15 GB.

## paired diffs with 3-SE
- floor_revert - candidate: +9.99 ms (3-SE 58.93) - within noise, the reverted floor matches the candidate.
- floor_revert - floor_current: -24682.23 ms (3-SE 147.76) - the revert restores the fast decode path.
- candidate - floor_current: -24692.22 ms (3-SE 111.77).

## verdict
The F3 attribution is confirmed: reverting the 9b04fa19 qmm.hip hunk returns gemma to ~60 tok/s, matching the candidate wheel within 3-SE, exactly as RULING-4640 expected (near 60 vs current 14.85). Model file bytes byte-identical across arms; the cache-peak regression signature disappears with the revert.

## artifacts
- raw/: 9 per-run result files + session.log + gemma-revert-analysis.json; wheel stamps and revert build log in this directory.
- The 9 raw probe logs are retained on the card box under /var/tmp/r453c-floor/gemma-revert/ and named in LOG-MANIFEST.json (banked=false).
