# R171 provenance

Source ruling: 2b7aaa69da2271c6784885d3215a41f464dda8a1. The scrub changes content only; no commit author or committer field is rewritten.
The nine targets are seven agent-home roots in lane scan artifacts and two unsplit personal-domain literals in scrubbers. Raw pre-scrub copies are kept outside the tracked tree under /tmp/r171-pre-scrub.
The five repository owner, repository-slug and pull-request lines are counted-not-actionable and remain unchanged. The final post-scan counts are agent_home=0, personal_domain=0 and repository_slug=5.
Every affected bank is restamped and checked with md5sum -c MD5SUMS. digest-pairs.json keeps target and manifest pre/post MD5 pairs together. No card, build, PR, merge, anchor change or vLLM change is made.

Detector: evidence/p13-1218/r171-tree-hygiene/scripts/r171_tree_hygiene.py::scan_tree. The exact split-literal pattern set is pattern-set.json. The shipped detector result is 4 hit lines and 0 lane-authored lines; the register scan result is preserved in detector-verification.json.
