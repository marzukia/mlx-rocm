# R179 provenance

BASE=9cedc895686f76560e075473667242cac0498bef
BRANCH=candidate/r116-retile
DECODE=FROZEN BUILD=NOT_RUN PR=NOT_RUN BOARD_RELABEL=NOT_RUN

The GPU lane was <OPERATOR>@<TAILNET>. The driver acquired <HOME>/gpu.lock.1 with flock and used TMPDIR=/var/tmp, HOME=/var/tmp, XDG_CACHE_HOME=/var/tmp, and PYTHONDONTWRITEBYTECODE=1. vLLM was not touched.

The final valid arms used the existing PR wheel 637ff91e27b1ed966bec41335bd6e674 and source head ff7bb2589018cc079e375d65d5d44e89dc19fffc. No wheel was built. Each result JSON carries its wheel MD5, wheel path, repo head, prompt hash, five rep records, and output gate. WHEEL-STAMPS.csv is the compact per-arm stamp table.

The output gate uses evidence/p13-1218/r168-pr-partition/results/profiled.json because the final arms are profiled. Its token stream is adc48af7fc0a03dc and its logits SHA256 is 4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7. The unprofiled reference db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 is retained in reference/graded-phi4-unprofiled.json. The profiler checksum difference is an instrument effect, not a flag-on defect.

Two earlier profiler attempts are retained under attempts/. They used a partial ROCm installation and produced no kernel CSV. The valid attempt used the full installation and produced four kernel CSV files. Personal identifiers were replaced in evidence content and relative trace paths only; git authorship was not rewritten. Raw CSV content was not modified by the scrub. See scrub-manifest.json and attempts/scrub-manifest.json.
