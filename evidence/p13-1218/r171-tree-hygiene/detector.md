# R171 detector and pattern set

Detector: evidence/p13-1218/r171-tree-hygiene/scripts/r171_tree_hygiene.py::scan_tree. The exact split-literal pattern set is committed in pattern-set.json; no identifier is duplicated as a self-reference.
The shipped detector is scripts/evidence_path_scan.py. Its final tracked-tree result is 4 hit lines and 0 lane-authored lines; raw output is outside the tracked tree at /tmp/r171-pre-scrub/shipped-detector-final.json.
The register scan finds 14 pre-scrub lines: 7 agent-home lines, 2 personal-domain lines and 5 repository-slug lines. The 9 actionable lines are scrubbed. The 5 repository owner, repository-slug and pull-request lines remain counted-not-actionable.
Final register-scan counts are agent_home=0, personal_domain=0 and repository_slug=5. The detector, scope and pattern set travel beside the counts in this bank.
