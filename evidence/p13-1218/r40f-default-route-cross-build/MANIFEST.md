# R40f evidence manifest

Terminal report: terminal.md and terminal.html. The report has no percentages and no decode arm.
Raw session: the preserved stage 1 and stage 2 logs, JSON results, RC files, build records, and driver records are under this directory.
Reproducer: scripts/r40f_analyze.py reads the preserved artifacts and writes analysis.json, terminal.md, and terminal.html.
Driver: scripts/r40f_driver.py preserves the capped launcher and its signal-safe DONE path.
Comparability: comparability.md and comparability.json name every stage flag set, the R40e trace-flag presence, per-session labels, and the code evidence for per-call trace cost.
Capture provenance: capture-md5sums.txt holds pre-scrub digests and scrub-manifest.json records content-only identifier neutralization.
Gate record: path-scan.json and line-wrap.json are generated before publication.

VOID_OUTPUT_DEFECT: Cloudy R40i ruling 2026-12-21T16:14:32Z; pointer=evidence/p13-1218/VOID-OUTPUT-DEFECT-RULING.md
