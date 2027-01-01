# R4960 correction card

- Run 4960 terminal: cancelled cancel-80 at 2027-01-01T13:01:12Z after 12274s; the battery had completed 70/70/150 at 12:34Z. Fleet reported no gates or terminal card.
- Correction head: `9840e1000a7ae93946573daac06cf3e2ccde7461` on `candidate/r4960-llama32-correction`; matched wheel `8f1f22252fe18a7e2eb4ee9416dc5497`; frozen prompt `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b` with 1021 tokens.
- Llama32 A/B: 10 processes, driver rc=0. Prompt, token and stream hashes match the banked anchor in every process.
- Unpacked arm: logits `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` matches the banked anchor in all five processes.
- Packed arm: logits `18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035` differs from the anchor in all five processes. Both arms are not byte exact; no performance pass is claimed.
- Targeted quantized tests: packed and unpacked each ran 47 methods with actual runner exit code 26. Each arm has 19 passes, 2 skips and 26 failures; method-level results are identical. Logs include five rc=124 timeouts and one rc=139 segfault per arm.
- Evidence: `MANIFEST.json` and scrubbed raw files under this directory. The raw archive is shared through webdrop separately.
- Gates: ruff check pass; ruff format check pass; pre-commit all five hooks pass; targeted tests fail as recorded; link check pass with downloaded archive MD5 255fecdf0699e971014680d6d0740695.
- PR #23 unchanged. No merge or deploy.
