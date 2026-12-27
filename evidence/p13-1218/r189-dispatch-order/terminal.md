# R189 dispatch-order recut

STATUS=FILE_ONLY_CPU_ANALYSIS_COMPLETE BUILD=NOT_RUN GPU_RUN=NOT_RUN DECODE=FROZEN CARD=NONE PR=NOT_RUN MERGE=NOT_RUN VLLM=UNTOUCHED
BASE=efce92e05d4d6fca06eb0b79ecfbb2f2643b5196
ANALYZER=evidence/p13-1218/r189-dispatch-order/scripts/r184a_analyze.py
CHANGE=selected() sorts window-selected rows by int(Dispatch_Id) before reference shape keying and ours greedy matching
INVERSIONS=ours_Cijk=434/878 reference_mul_mat_q=68/1260; independently recomputed from file order
OURS_K3072=6.221348 ms/pass versus banked=12.573766; delta=-6.352418
OURS_K8192=20.81784475 ms/pass versus banked=14.46542675; delta=+6.352418
OTHER_SHAPES=unchanged; reference columns=unchanged under the analyzer's existing matched-prefix basis
CLASS_TOTALS=UNCHANGED ours=68.02744799999999 reference=59.74836925; read(c)=NOT_FIRED
CLUSTERS=combined 3072-launch largest adjacent gap=0.438004 ms between 0.208042 and 0.646046; rep4 boundary outliers retained
READ_A=OURS_SIDE_FIRED_WITH_REP4_BOUNDARY_CAVEAT K=8192 named matrix defect and ordering bug recorded as instrument finding
READ_B=NOT_FIRED ours rows did not remain at banked mixture means
REFERENCE_BASIS_CAVEAT=see AUDITOR-BASIS.md; auditor all-10 reference values are not substituted into the R189 analyzer output
DIFF=PER-SHAPE-DIFF.csv; dispatch evidence=dispatch-order.json
NO_SPEED_SENTENCE; no build, card, PR, merge, board relabel, or anchor change
