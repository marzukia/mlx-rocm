# R198 Arm 2 round-3 provenance

RAW score directories were fetched from Thebox /var/tmp and scrubbed; binary npy arrays are byte-for-byte copies. BUILD files are the explicit build-result env records for source heads 78c8dc11, 8e52a2f1, and af428834.
LATEST score source=wheel 96a1186156428a88f765cffa0c948ca0; PRODUCT_HEAD=af42883494cbf8471e2b28f9c6d03b7d06ce3d78; live probe=/var/tmp/r198-scripts/r198_score_probe_live.py.
The flag-on run hit rc=124 at 60.214 s. Live stderr contains K=8192 enter and timeout lines, including path=timeout with status=-1 and status=0. The process was killed by the driver cap; no flag-on payload exists.
gdb and perf could not attach under kernel ptrace/perf policy; the fd diagnostic captured the deleted temporary stderr file directly. Git authorship is unchanged.
