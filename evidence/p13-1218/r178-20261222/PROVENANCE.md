# R178 provenance

BASE=a0bdc99da2f4810e468064cadfc537d46cb1a873 BRANCH=candidate/r116-retile

DRIVER=/tmp/r178_analysis.py MD5=08942605c9836af948566aa2f9deb02e; branch-tip copy=evidence/p13-1218/r178-20261222/scripts/r178_analysis.py MD5=08942605c9836af948566aa2f9deb02e; equality=PASS at commit cdd4f9d71fe9ec67e74ff6f8239ae921022d033b.

LAUNCHER=scripts/run-r178.sh MD5=1c6aad5eb647c23aa929c61d10c0f292; driver and launcher are snapshotted in this evidence directory.

SOURCE=mlx/backend/rocm/quantized/qmm.hip MD5=67320bf3c26502b815c410334a1353d8

TRACE_MD5=f270384c62b11371198b58098833d195 LOG_MD5=85860d43c83f625a29861001b3422100 RAW_MD5=08c661e75a2acd0f957db0bf6e4a653a; the streaming audit rechecked all three against the driver output.

PACKAGE mlx-lm version=0.32.2 installed generate path=<HOME>/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx_lm/generate.py MD5=b6d0fc6763a7cabedff830e8ea7ab1e7; modeling_phi3 path=<HOME>/models/Phi-4-mini-instruct-q8full/modeling_phi3.py MD5=9a7b2286e751066858ac8562458f14c1; installed Transformers version=5.27.1 and its modeling_phi3 MD5=283aa1fdd254a2ac9b354bbf52f78066; tree match=NONE_AT_BASE.

NO_INSTRUMENT_FORK=repository instruments are read by path at a0bdc99d; the scratch driver is unchanged and stamped in every result; NO_WIN_CLAIM; decode=FROZEN; build=NOT_RUN; card=NONE.

Raw scratch inputs and the reference worktree are preserved. Personal identifiers are scrubbed from evidence content only; git authorship is unchanged.
