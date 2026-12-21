# R40e evidence manifest

Terminal report: terminal.md and terminal.html. The report has no percentages and no decode arm.
Correction record: analysis.json includes pooled per-face relative outlier checks, VOID_BOARD_WHEEL_MISMATCH control status, and the mandatory DONE-line defect.
Raw session: the preserved battery, clean-cache, identity, phi4, build, log, RC, JSON, and binary logits artifacts are under this directory.
Reproducer: scripts/r40e_analyze.py reads the preserved artifacts and writes analysis.json, terminal.md, and terminal.html.
Scrubber: scripts/r40e_scrub.py performs content-only identifier neutralization. Raw originals remain on the host.
Capture provenance: capture-md5sums.txt holds pre-scrub digests, remote-mtimes.txt holds remote artifact timestamps, and scrub-manifest.json records content changes.
Gate record: path-scan.json reports zero identifier hits. The line-wrap detector reports zero hits.
Session caveat: the driver log stopped updating after an interrupted SSH call; session.env and per-stage artifacts are retained separately.
