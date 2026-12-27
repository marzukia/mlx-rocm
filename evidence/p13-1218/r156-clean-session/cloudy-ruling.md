# Cloudy R155/R156 rulings

R156: INSTRUMENT_FINDING ACCEPTED at c6d4cd4. FUNDED_BASELINE=NONE is correct because phi4 is contaminated and llama32 coverage is 0.830024. Cloudy bounded the contamination and allowed the 3.7x per-layer rate as the funding baseline; the contaminated label remains in force.

R155: ACCEPTED as the pricing page at 9c4686d. The missing launch remains UNEXPLAINED. Cloudy's byte-traffic funding decision is PROVISIONAL pending cope-check 4186; no candidate build is funded by this record.

LAUNCHER_CONTROL: the launcher now prints each per-face and per-arm output directory and refuses to start when the target directory is non-empty. This addresses the analyzer output-clobber class without changing the preserved raw results.

VALIDATION: bash -n passed. The directory-guard behavior check passed with empty=false and nonempty=true. No GPU run or candidate build was performed for this control change.
