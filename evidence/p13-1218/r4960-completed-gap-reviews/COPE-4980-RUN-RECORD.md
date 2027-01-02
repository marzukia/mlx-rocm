# RUN RECORD — COPE-4980 / run 4983

- Card: https://github.com/marzukia/mlx-rocm/blob/cope/4980-r4980-judgement-audit/cope-4980-CARD.md
- Branch: `cope/4980-r4980-judgement-audit`
- Base: `e844ed7f08f9574bd29a8cbf35bbf56c96097607`
- Verdict: **BROKEN as written; HOLD direction remains supported.** Assertion 5's pre-scrub identifier counts are contradicted by the established nine-pattern scan (matrix 4, attention 2, not 5 and 3); scrubbed counts are 0 and 0.
- Delivery: hosted GitHub and `/srv/fleetwork/mlx-rocm.git` bare mirror; matching branch readbacks are required at exit.
- Gates: Ruff check, Ruff format check, and targeted tests are **NOT RUN** because this audit changes Markdown files only. No gate is represented as a pass.
- CI/merge/deploy: no CI wait, merge, or deploy. Open PR #23 was read as unchanged at `1aea7c32ca6caf222461c09082c18c3a3a0e1d02` during the audit.
