# R424 protocol

- Pairing: 12 adjacent process pairs, 20 steady repetitions per arm; cold repetition excluded by the probe's existing steady window. All repetitions are retained in ANALYSIS.json.
- Retained mean: for each pair, compute the mean of the 20 repetition-matched OFF-minus-ON differences, then take the mean and sample SEM across 12 pairs.
- Median of pairs: for each pair, take the median of the 20 repetition-matched OFF-minus-ON differences, then take the mean and sample SEM across 12 pairs.
- Trimmed mean: for each pair, remove the two lowest and two highest of the 20 repetition-matched differences, take the mean of the remaining 16, then take the mean and sample SEM across 12 pairs.
- Power rule: stop and re-price when the observed pair SEM exceeds 0.5 ms at 12 pairs. The ordered primary estimators are median-of-pairs and trimmed-mean; the retained mean is preserved as context.
- Realized count: sum the kernel's identity-skip-summary records per arm and verify skipped + executed = total. The ON aggregate is 19,628,424 / 27,708,096; OFF is 0 / 27,724,416.
- Gates: output digests must match the shipped control, every arm must print the expected flag value, and dynamic_smem must not exceed 32,768 B.
- Tail: count steady walls above each arm's own median plus 20 ms; report ON/OFF counts and exact two-sided Fisher p.
