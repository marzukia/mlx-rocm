# R161b/R163 provenance
RAW_SESSION: /tmp/r161b-r163-raw/session; the original raw files remain there and the bank copy is content-scrubbed only.
SESSION_TERMINAL: session/terminal-raw.log and terminal.md are byte-identical copies of the raw machine terminal; no result or log bytes are edited by presentation.
REFERENCE: cli MD5=ed1c14f381a2fc1a46ed058ded5f1854; GGUF MD5=638ab78d9a60d636c768b0f0dbf9dcf7; llama repo head=9ad28c31f576d14d681ab4880dea4d61ad112af1.
PR_RE_TILE_OFF: source head=ff7bb2589018cc079e375d65d5d44e89dc19fffc; library MD5=637ff91e27b1ed966bec41335bd6e674; retile_env=0; r159_env=unset.
FIXED_CANDIDATE: source head=61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db; library MD5=55bcfe4403f4ec78ae1006ea76d79508; comparison stream=598bd8ec5ebcbb73.
ANALYSIS: scripts/r161b_r163_analyze.py recomputes token, prompt, digest, output-class, log, and session checks from the preserved raw JSON and logs.
SCRUB: content-only path and identifier neutralization; git authorship untouched; raw originals remain on the host.
SCOPE: decode=FROZEN; build=NOT_RUN; label=CANDIDATE_DENOMINATOR_NOT_YET_GRADED; no PR; no merge; vLLM=UNTOUCHED; no anchor change.
