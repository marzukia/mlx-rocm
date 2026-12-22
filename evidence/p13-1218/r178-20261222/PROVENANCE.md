# R178 provenance

BASE=a0bdc99da2f4810e468064cadfc537d46cb1a873 BRANCH=candidate/r116-retile

DRIVER=/tmp/r178_analysis.py MD5=08942605c9836af948566aa2f9deb02e; branch-tip copy=scripts/r178_analysis.py; equality checked after commit.

LAUNCHER=scripts/run-r178.sh MD5=ed8f5efd846fefb5debf1aabdf206458

SOURCE=mlx/backend/rocm/quantized/qmm.hip MD5=67320bf3c26502b815c410334a1353d8

TRACE_MD5=f270384c62b11371198b58098833d195 LOG_MD5=85860d43c83f625a29861001b3422100 RAW_MD5=08c661e75a2acd0f957db0bf6e4a653a

LIBRARY_PROBE distribution mlx-lm=PackageNotFoundError; module mlx_lm=ModuleNotFoundError; PACKAGE_VERSION=NOT_AVAILABLE; INSTALLED_PATH=NOT_AVAILABLE

LIBRARY_FILES generate=/tmp/r177-model/mlx_lm_generate.py MD5=b6d0fc6763a7cabedff830e8ea7ab1e7; modeling_phi3=/tmp/r177-model/modeling_phi3.py MD5=9a7b2286e751066858ac8562458f14c1; TREE_MATCH=NO; git ls-files returned no matching paths

NO_INSTRUMENT_FORK=repo instruments read by path at a0bdc99d; scratch driver copied into evidence and stamped in every result; NO_WIN_CLAIM; decode=FROZEN; build=NOT_RUN; card=NONE
