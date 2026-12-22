# R211 provenance answer and order

RULING 4316 ACCEPTED the R210 page at record aee9ca0a. ORDER R211: one flagged C1 build, one wheel for both arms, paired graded prompt runs, raw per-repetition walls, and the 4.6 ms bar. Decode FROZEN; PR #14 remains at ff7bb258; anchors UNCHANGED.

PROVENANCE ANSWER: the median magnitude ratio 0.2330 and the 19.0 percent sign-flip rate are recorded at evidence/p13-1218/r187-r188-attention-candidate/RULING-4287.md:22. They came from run 02-gqa, recorded at evidence/p13-1218/r187-r188-attention-candidate/ruling-4285/terminal.md:14, with source_head=1a939edcfeaee69ad7102d653fd9e8dc806983f8 and wheel_md5=0c8bd99d481c7ba1e5c6afca919cf148 in the accompanying analysis.json. The candidate stream de564b4a6b5c596a differed from control stream adc48af7fc0a03dc. FORM=RETIRED_CANDIDATE: the GQA-derived three-slot, four-split reference partition, not the shipped kernel.

C2 and C3 therefore price a fix to a problem the shipped code does not have and remain FROZEN until a shipped-state baseline exists. C1 is the only build: MLX_ROCM_MULTIPLY_TILE_LAYOUT=1 selects a 16-row, one-wave WMMA multiply layout without split or combine. The flag-off arm uses the unchanged shipped layout. Product delta and insertion count are named in the commit message.
