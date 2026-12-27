# R454 corrected MTP k=1/k=3 terminal card

- **MTP FOLLOW-UP COMPLETE WITH A RUNNER RECORD FAULT: BOTH RESULT FILES EXIST AND BOTH LEGS RETURNED status=ok. THE BOARD WAS NOT EDITED.**
- k=1: 336/435 accepted/evaluated = 77.241379%; matched-basis 57.526349 tok/s = 34.037246% of anchor; 99 rewind tokens. k=3: 465/696 = 66.810345%; matched-basis 41.371167 tok/s = 22.587446% of anchor; 231 rewind tokens.
- Each leg printed three identical per-rep counter rows. The corrected probe emitted 257 tokens per rep against requested 256; the overshoot is retained as an instrument finding.
- The tool disconnected the runner before arm/DONE stamps. Observed result timestamps span 46 s; runner rc is unrecorded. No exit code or DONE stamp is invented.
