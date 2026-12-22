# Pin-off gate-page provenance

SOURCE_ARRAYS=arm1/raw/results/logits_01-control.npy, logits_02-pin-off.npy, and logits_03-pin-off.npy; the two pin-off arrays are byte-identical.
GENERATOR=arm1/ruling-4291/gate_page.py; OUTPUT=analysis.json and GATE-PAGE.md in this directory.
RANK_BASELINE=zero-based median of 0..200063, equal to 100031.5; rank figures are zero-based and are labelled as medians or extrema.
ARRAY_SCOPE=one output step across 200064 vocabulary slots, never per-position. Git authorship is unchanged; no build, card, PR, merge, anchor change, board relabel, decode, or vLLM operation.
