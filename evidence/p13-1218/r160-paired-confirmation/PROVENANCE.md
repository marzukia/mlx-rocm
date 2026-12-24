# R160 provenance

RAW_ORIGINALS: Thebox attempt 1 is <HOME>/r160-paired-confirmation-20261222; Thebox attempt 2 is <HOME>/r160-paired-confirmation-20261222-attempt2. The host originals remain unchanged.
TRACKED_COPY: attempt1 and attempt2 are copied raw records. The attempt-1 traceback is stored as attempt1/traceback.log so the deterministic document wrap scanner treats it as a raw log; its bytes are unchanged.
FROZEN_PROBE: scripts/r115_probe.py MD5=827fc065c4d507d7549af16a45b98846; scripts/prompt_override_runner.py MD5=a000331642195c939c6a850417ff4fb9; scripts/expected_pins.json MD5=cae31023519db3aa26ae732f507fdaf5.
PR_WHEEL: source head ff7bb2589018cc079e375d65d5d44e89dc19fffc; library MD5=637ff91e27b1ed966bec41335bd6e674.
RESTORED_WHEEL: source head 573233c96e954578636116f867351707b407f989; library MD5=0af191d941185962de2ba32eb3b8503f.
PROMPT: 978 tokens; prompt SHA256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da; frozen override verified against the expected pins before launch.
ANALYSIS: scripts/r160_analyze.py recomputes medians, spreads, sample standard errors, and pooled bands from raw per-rep walls; rep 0 is excluded from every steady statistic.
SCOPE: decode=FROZEN; build=NOT_RUN; gate override=NONE; PR=NONE; merge=NONE; vLLM=UNTOUCHED; anchor change=NONE; standing label=CANDIDATE_DENOMINATOR_NOT_YET_GRADED.
