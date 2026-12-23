# Candidate A design provenance

BASE=ff7bb2589018cc079e375d65d5d44e89dc19fffc; PRODUCT_DIFF=mlx/backend/rocm/flash_attention_wmma.hip only.
CHANGE=Q fragments are loaded once into registers before the K/V loop. The Q and K/P shared tiles are aliased after those fragments are resident. Q and K use a padded DW+8 stride; V remains an unpadded global-scratch tile. The reference-compatible mask reserve is 2304 B. At D=128 the requested local share is 17408 B for KV plus 2304 B mask = 19712 B, below the 32768 B ceiling.
LAUNCH_BOUND=256 remains unchanged from the control base. The RDNA launch prints block_size=128 and declared_bound=256; this is not presented as the R228 declared-equals-launched geometry change. OCCUPANCY_GAIN=NONE; effective co-residency remains capped by the reference register block model at 2.
IDENTITY_REQUIREMENT=the graded run must reconcile to stream adc48af7fc0a03dc, all eight expected token ids, and logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 before any wall is accepted.
PREDICTION=the R227 prediction was an attention-class bound, not a measured candidate price. R230 measures paired harness walls only; rocprofv3 attribution remains unavailable.
