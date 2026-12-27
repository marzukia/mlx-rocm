# R449 scrub regime

- The tracked files are content-scrubbed copies. Raw originals remain on Neon under `/var/tmp/r449-output-attempt1`, `/var/tmp/r449-output-attempt2`, `/var/tmp/r449-output`, and `/var/tmp/r449-dry`.
- Replacements use `<HOME>`, `<HOSTNAME>`, `<CARD_IP>`, `<TAILNET>`, `<GUEST_LAN>`, `<GUEST_USER>`, `<GUEST_MODELS>`, `<PERSONAL_DOMAIN>`, `<PERSONAL_EMAIL>`, `<OPERATOR>`, and `<PERSONA>`.
- No wall time, token stream, class count, coverage value, library digest, tool digest, or run timestamp was changed by the scrub.
- Each per-run JSON retains `pre_scrub_run_digest`, the digest computed by the instrument before path scrubbing. Its `run_digest` is recomputed over the tracked payload after the scrub, and `digest_regime` names that transformation.
- `GATE-ANALYSIS.json` is a derived file-only gate readout. It does not alter the raw probe records.
