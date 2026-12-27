# R454 G5b-4 terminal card

- **G5B-4 COMPLETE UNDER A KNOWN-DIVERGED SCORE SURFACE: 18/18 RESULT FILES. NO SCORE PASS OR MERGE IS CLAIMED.**
- The run used one record-tip wheel for both arms, with packed=1 versus packed=0, three processes per arm on phi4-mini, mistral-7b and gemma-4-e4b. Every Phi4 output stream and pinned token list matched; each arm logits digest is retained beside the speed reading.

- gemma-4-e4b: packed1 decode 58.997950 tok/s lane = 54.729082% of anchor (matched 59.113406 tok/s = 54.836184%); packed0 decode 49.348099 tok/s lane = 45.777457% (matched 49.444671 tok/s = 45.867041%); paired decode delta mean -1693.683997 ms. Prompt packed1 3037.249748 tok/s = 77.722753% of anchor; packed0 2891.619161 tok/s = 73.996089%.
- mistral-7b: packed1 decode 93.964074 tok/s lane = 86.205572% of anchor (matched 94.147957 tok/s = 86.374272%); packed0 decode 88.272041 tok/s lane = 80.983524% (matched 88.444785 tok/s = 81.142005%); paired decode delta mean -350.675187 ms. Prompt packed1 4173.044690 tok/s = 99.407911% of anchor; packed0 4016.051182 tok/s = 95.668100%.
- phi4-mini: packed1 decode 91.628043 tok/s lane = 82.030477% of anchor (matched 91.807355 tok/s = 82.191007%); packed0 decode 74.158761 tok/s lane = 66.391013% (matched 74.303886 tok/s = 66.520936%); paired decode delta mean -1313.726932 ms. Prompt packed1 2602.594700 tok/s = 27.084687% of anchor; packed0 4466.635329 tok/s = 46.483389%.

- The answer key was not re-pinned. The known logits divergence is a score-surface change, not a hidden score pass. G5c and corrected MTP legs are banked separately under `r454-g5c/` and `r454-mtp-fixed-legs/`.
