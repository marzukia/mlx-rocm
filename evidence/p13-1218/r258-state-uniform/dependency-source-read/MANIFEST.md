# Manifest

- `installed-generate.py` and `installed-cache.py`: captured installed dependency copies.
- `upstream-v0.32.2-generate.py` and `upstream-v0.32.2-cache.py`: pristine matching-version upstream copies.
- `upstream-main-generate.py`: current-main cross-check copy at the commit recorded in `SOURCES.json`.
- `generate-v0.32.2-to-installed.txt`: unified matching-version generator diff.
- `cache-v0.32.2-to-installed.txt`: matching-version cache comparison result.
- `REPORT.md`: findings and peer question.
- `SOURCES.json`: source identities and hashes.
- `MD5SUMS`: digests for every file in this directory except `MD5SUMS` itself.

The bank is evidence only. It does not apply a code change, alter an anchor, restart vLLM, or consume a measurement card.
