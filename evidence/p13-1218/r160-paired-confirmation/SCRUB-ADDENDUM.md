# R160 scrub addendum

LIVE_HELPER=scripts/r20b_scrub.py
CHANGE=DOMAIN is built from the split parts "junk" and "yard\\.sh"; one line; no authorship change; historical evidence copies are untouched.
TEST=The live helper compiles and replaces a fixture domain with <DOMAIN>; the scrub fixture passes.
TREE_SCAN=FULL_PATTERN_LINES=4; BARE_PREFIX_LINES_BEFORE=8; BARE_PREFIX_LINES_AFTER=7; LIVE_HELPER_BARE_PREFIX_LINES=0; HISTORICAL_COPIES_UNTOUCHED=2
