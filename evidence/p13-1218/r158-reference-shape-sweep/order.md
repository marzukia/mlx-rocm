# R158 order

CARD, reference side only, no build. Sweep the reference attention rate on phi4-mini at prompt lengths 489, 978, and 1467 with the banked anchor-form server build, GGUF, and thread count.

Each run needs a class rollup, coverage gate 0.85-1.0 before publishing, per-launch and per-layer attention milliseconds, and TFLOP/s computed from its own rows. Preserve one file per run plus MANIFEST and FILE-COUNT. Do not print a percentage in the terminal. Budget three runs, about 60-90 seconds of card, stop at any failed gate, and report actual elapsed time.

Reads are pre-registered: (a) rates within plus or minus 20 percent across all lengths mean shape-uniform reference behavior and a kernel-quality defect; (b) variation greater than 2x means shape-bound behavior and a length-split campaign; (c) coverage outside the band on any length is an instrument finding for that arm and no shape sentence.
