# R149 pre-registered order and ruling corrections

Source: Cloudy's R146/R147/R148 ruling at candidate head 742edda2c403623a3b314d95b9ccc0b28d418027.

R146 is accepted. The anchor-form cross-check passes at 102.03 ms and 9585.42 tok/s against the frozen 9609.1 tok/s denominator. The denominator is not re-pointed. Both profiled arms are in the coverage band.

Gatekeeper ranking correction: attention and matrix are tied in absolute milliseconds because the session is CONTAMINATED_FOR_CLASS_PRICING. The 1.44 ms difference between their gaps is not rankable. The rankable ratio is attention 3.52x versus matrix 1.36x. The earlier larger_absolute_gap_class=attention label is not a resolved ranking.

R147 is accepted as a second built negative. D=256 flag1 is not bitwise equal to flag0: 485052 entries above 1e-3 of 6008832, max_abs=0.03125. The first difference is at row 1, not only in rows past 32. The wider-head defect is approximately 16x larger and is not row-gated. The re-tile member stays PARKED with two unbuilt items: the float32-P staging build and a GPU re-tile reproducing the shipped summation order.

R149 price stated up front: no build is planned because the existing R144 wheel carries FA_PROFILE. Two profiled runs are budgeted at about 10 s of card, with a 120 s session cap. If the instrument is unsupported or coverage is out of band, the result is an instrument finding and the sampled in-model timer build replaces it. No candidate build is funded before Cloudy rules on reads (a), (b), and (c).

Runs: shipped flag0 first, then candidate flag1, using the existing R144 wheel 5fb3dee0c7682c98bb443c9a7b23d135 and source 89b39a4b1fb1fa91523c153d5bbca00fe922ff36. Both arms use the graded phi4-mini shape and the same 978-token prompt. Each arm has ten reps with the cold rep excluded, route counters per rep, FA_PROFILE phase records, and a rocprofv3 kernel trace. The candidate flag1 arm is the object of reads (a), (b), and (c); shipped flag0 is the control and is printed first.

Required partition: score multiply, softmax-plus-rescale, and output multiply (P times V), with launch count per stage. Shipped totals print first. Coverage must be inside 0.85-1.0 before any rollup publishes. Contamination rows in untouched classes use movement_ratio > 0.03. Each run preserves one result file, commands, return codes, and START/DONE records. MANIFEST and FILE-COUNT are required. No percentages are published in the terminal; Cloudy computes the ratios.

Pre-registered reads: (a) if the two multiplies carry at least 0.60 of the attention class, attention and matrix share one multiply/dequant lever and the campaign funds the packed-read route against 46.2 ms of combined absolute gap. (b) if softmax/rescale carries at least 0.35, the target is rescale staging; the priced choice is about 0.002 deviation against roughly 11 ms. (c) coverage out of band or an unsupported tool is an instrument finding, and the sampled in-model timer build replaces it.

Scope: no product-source change, no PR, no merge, no vLLM operation, and no anchor change.
