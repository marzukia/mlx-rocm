# R40R denominator-board provenance

STATUS: PARTIAL_BOARD_GATE_STOP. The complete 56-cell design was attempted, but the ordered CHURNED gate stopped attempt 2 after five cells. Four cells PASS, one cell CHURNED, and 51 cells NOT_RUN. No cell is averaged away.

SOURCE: PR head ff7bb2589018cc079e375d65d5d44e89dc19fffc with wheel 637ff91e27b1ed966bec41335bd6e674. Restored head 573233c96e954578636116f867351707b407f989 with wheel 0af191d941185962de2ba32eb3b8503f and MLX_ROCM_R159=1.

DRIVERS: window A uses r115_probe.py md5 827fc065c4d507d7549af16a45b98846 with R115_TIMER_ARM=1. Window B uses the preserved r70_probe.py md5 5d146fba2cac726ffa50c913740d6821. The prompt override wrapper md5 is a000331642195c939c6a850417ff4fb9 and leaves both probe files unchanged.

PROMPT: llama32-3b uses the preserved frozen payload <HOME>/r140-partition/llama32-prompt.json, md5 461d23bee8cf94b8e12d586a06c168ba. The expected-pin payload md5 is cae31023519db3aa26ae732f507fdaf5. Other faces use the probe identity prompt.

RAW: unmodified originals remain on Thebox under r40r-denominator-board-attempt1-preflight-20261222, r40r-denominator-board-20261222, and r40r-denominator-board-20261222-attempt2. Local raw copies are under /tmp/r40r-raw. The bank contains content-only identifier neutralization; git authorship is untouched.

SCOPE: no product code commit, PR, merge, anchor change, answer-key change, or vLLM change. The standing label is CANDIDATE_DENOMINATOR_NOT_YET_GRADED and the gate word is NONE_OPERATOR_DECIDES.
