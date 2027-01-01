# R4960 stream-pin correction card

- Source head: `694dea533dadbf85f78741a58a9a1698efb0a610`; matched wheel `8f1f22252fe18a7e2eb4ee9416dc5497`; frozen prompt `2621dc4effbd5326801785b7da2b452bc735a5d344bf6550a0289f604999a93b` with 1021 tokens; one-token stream pin `6ae9e4d22c4670b9`.
- Llama32 A/B: 10 processes, driver rc=0. Prompt, token, stream and `stream_bank_match` gates are true in every process.
- Unpacked arm: logits `11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369` match the banked anchor in all five processes.
- Packed arm: logits `18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035` differ from the anchor in all five processes. Both arms do not match the reference, so no performance pass is claimed.
- Targeted quantized tests: packed and unpacked each returned actual runner exit code 27. Each arm ran 47 methods with 18 passes, 2 skips and 27 failures. Three method results differ between arms: `test_gather_qmm_global_scale`, `test_qqmm` and `test_qqmv`.
- Evidence: `MANIFEST.json` and scrubbed raw files under this directory. The raw archive is shared through webdrop separately.
- Gates: ruff check pass; ruff format check pass; pre-commit all five hooks pass; targeted tests fail as recorded; webdrop link check pass with downloaded archive MD5 `8d95ae615fbf656337867eb912716576`.
- PR #23 unchanged. No merge or deploy.
