# R4960 RULING-4984 terminal

VERDICT: HOLD. PR #23 remains blocked. No merge or deploy is authorized.

- Candidate head `c3b59f3e41380f4197f0df079bae2b6d766290e2`.
- Rollback head `a68409628a769bb6d9ee3f14f82cfd6a63b69f55`.
- Candidate wheel MD5 `e14f0ba5be98de041fff43702445239b`; rollback wheel MD5 `cec04152ad09318362ffa99c7b1417ac`.
- Candidate libmlx MD5 `903a30c12435f2aa9b9bfa124580191a`; rollback libmlx MD5 `506556904a2537e8fb4afb80292e1001`.
- Raw archive handle `r4960-ruling4984-raw.tar.gz`; MD5 `297e3def1753c201ebbac7ab218d29bc`; SHA256 `c8c9c88ddeb8809edb80818dd84514fcd97620efe63375e89510cd810a64d522`.
- MTP capture gates pass `True` across `30/30` processes; rotated order pass `True`.
- Direct arm byte-exact gate pass `False`; performance gate pass `False`.
- External reference gate pass `False`; status: prior banked evidence; no new external reference run in this lever.

## MTP measurements and raw payload hashes

- MTP rollback k=1: median `31.037264` tok/s, percent of banked anchor `18.364158%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- Raw payload hashes rollback k=1: logits SHA256 `c32f9bb13874138b1dac417ad105dc8444d2ebe532421c0b79d84d29114bab74`; stream_tokens SHA256 `ebc2b8957ec6f13688c08dc36704477271d644cb33ed5d0845ec4aa164f3e5ab`.
- MTP rollback k=2: median `22.766006` tok/s, percent of banked anchor `12.949210%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- Raw payload hashes rollback k=2: logits SHA256 `c32f9bb13874138b1dac417ad105dc8444d2ebe532421c0b79d84d29114bab74`; stream_tokens SHA256 `ebc2b8957ec6f13688c08dc36704477271d644cb33ed5d0845ec4aa164f3e5ab`.
- MTP rollback k=3: median `18.056432` tok/s, percent of banked anchor `9.858284%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- Raw payload hashes rollback k=3: logits SHA256 `c32f9bb13874138b1dac417ad105dc8444d2ebe532421c0b79d84d29114bab74`; stream_tokens SHA256 `ebc2b8957ec6f13688c08dc36704477271d644cb33ed5d0845ec4aa164f3e5ab`.
- MTP candidate k=1: median `43.466708` tok/s, percent of banked anchor `25.718424%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- Raw payload hashes candidate k=1: logits SHA256 `9c50e857ad3e4d5fb0c8d90f7cfe41c423c977f75d407da9643d489df846792a`; stream_tokens SHA256 `a245289d3e9ac7979c9c1eb7983944089deaad6cd52dad67dade9a6a322f66c0`.
- MTP candidate k=2: median `39.891123` tok/s, percent of banked anchor `22.689906%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- Raw payload hashes candidate k=2: logits SHA256 `9c50e857ad3e4d5fb0c8d90f7cfe41c423c977f75d407da9643d489df846792a`; stream_tokens SHA256 `a245289d3e9ac7979c9c1eb7983944089deaad6cd52dad67dade9a6a322f66c0`.
- MTP candidate k=3: median `36.822945` tok/s, percent of banked anchor `20.104250%`, draft acceptance `0.000000`, processes `5`, all gates `True`.
- Raw payload hashes candidate k=3: logits SHA256 `9c50e857ad3e4d5fb0c8d90f7cfe41c423c977f75d407da9643d489df846792a`; stream_tokens SHA256 `a245289d3e9ac7979c9c1eb7983944089deaad6cd52dad67dade9a6a322f66c0`.

## Direct arm comparisons

- Compared `15` arm/run pairs; byte-exact pairs `0/15`; exact elements `3765`; unequal elements `3721035`.
- Preserved failed capture attempts: `1`; details are in the raw archive.

## Targeted pytest

- Tests `46`; counts `{"COLLECTION_ERROR": 0, "ERROR": 0, "FAIL": 44, "PASS": 0, "SKIP": 2, "TIMEOUT": 0}`; runner exit `44`.
- Independent OS wait return `44`; runner-reported exit `44`; independent wait match `True`.
- Session fingerprint gate pass `True`; test-count gate pass `True`; pytest gate pass `False`.

## Scope

- PR #23 remains blocked. No merge, deploy, anchor change, history rewrite, answer-key change, or vLLM change is made.
- No numerical performance gain is claimed before the required gates pass.
