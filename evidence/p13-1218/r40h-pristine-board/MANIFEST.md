# R40h evidence manifest

Terminal report: terminal.md and terminal.html. The report has no percentages and no decode arm.
Raw session: the preserved stage 1, stage 2, bad-case, driver, JSON, and RC artifacts are under this directory.
Reproducer: scripts/r40h_analyze.py reads the preserved artifacts and writes analysis.json, terminal.md, and terminal.html.
Driver: scripts/r40h_driver.py preserves the 420-second capped launcher, empty-environment gate, deliberate bad case, and signal-safe DONE path.
Pristine gate: every real arm records MLX_ROCM_VARS=EMPTY and ASSERTION=PASS. The deliberate bad case records MLX_ROCM_VARS=NOT_EMPTY and ASSERTION=FAIL_VOID.
Trace bracket: analysis.json keeps pristine and trace-on sessions separate and reports the subtraction, including the negative R159 estimate.
Capture provenance: capture-md5sums.txt holds pre-scrub digests and scrub-manifest.json records content-only identifier neutralization.
Gate record: path-scan.json and line-wrap.json are generated before publication.

VOID_OUTPUT_DEFECT: Cloudy R40i ruling 2026-12-21T16:14:32Z; pointer=evidence/p13-1218/VOID-OUTPUT-DEFECT-RULING.md
