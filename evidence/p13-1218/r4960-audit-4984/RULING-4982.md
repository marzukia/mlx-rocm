# RULING-4982 — unclean RULING-4981 audit terminal

VERDICT: VOID-WITH-RERUN. Run 4984 produced no accepted audit card.

Run 4984 ended unclean at `2027-01-02T03:34:27Z` with kill reason `mem-soft`, memory peak `12127223808` bytes against a `12G` cap. Gate results are absent, `pushed=false`, and no branch was delivered. Salvage ref `fleetwork-salvage/4984` at `a445e665cb49eac80da0c08752d328b9a7a790fb` is preserved on the bare mirror. The worktree retains untracked `.tmp/`; the API `dirty_at_end=false` field is not cleanliness proof.

Token accounting, not a performance measurement: input plus output plus cache-read was `2648881`; reasoning was `22767` and is reported separately. No token limit was set. Wall time was `459` seconds. The handoff records context-threshold and empty-final triggers; the live verdict is null.

## Required next action

Preserve the original run row, salvage, and worktree. Obtain the operator deviation before a fresh memory-bounded audit of RULING-4981. No silent retry, direct database edit, deploy, remote-history rewrite, anchor, gate, answer-key, or vLLM change is authorized.
