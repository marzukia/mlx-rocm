# R189 order

Cloudy's RULING-4265 at `evidence/p13-1218/r184a-20261222/RULING-4265.md:45-57` and the audit card at `evidence/p13-1218/cope-1222c/card.md` order a file-only, CPU-only R189 recut with no card.

Change only the analyzer row selection: sort window-selected rows by `int(Dispatch_Id)` before reference shape keying and our greedy grid match. Re-run over the banked traces and publish the new `PER-SHAPE.csv` plus a per-shape diff against the banked `PER-SHAPE.csv`.

Pre-registered reads are preserved: (a) our rows approach the auditor's 6.22 and 20.82 ms/pass with separated per-launch clusters, naming the K=8192 matrix defect and the ordering bug as an instrument finding; (b) rows remaining near 12.57 ms with mixture means would contradict the auditor; (c) any class-total movement would require wholesale partition re-derivation.

The modified analyzer is an applied file under this R189 directory and is run by its repo path. Each attempt has a separate output directory. No build, GPU run, card, PR, merge, board relabel, anchor change, or vLLM operation is authorized. Decode remains FROZEN.
