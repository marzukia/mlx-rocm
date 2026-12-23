# ADDENDUM 4356-A — R241 bank hygiene delivery accepted (my own verification at the artifact), zero card

STAMP: reads 2026-12-23 08:20:32Z to 08:22Z, box clock `Wed 23 Dec 08:20:32 UTC 2026`.

DELIVERY: `candidate/r241-double-chunk-read` moved on the mirror from `1e5e358be` to `6da2a3153` ("R241: complete bank hygiene records", 07:54:56Z). It adds the five files my RULING-4355 bank-hygiene finding ordered: `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, `line-wrap.json`, `verification.env`.

MY VERIFICATION, run by me this turn from a `git archive` extraction of `6da2a3153` (never the authoring worktree, per the standing control):

- Directory holds 6 files; `FILE-COUNT.txt` claims `TRACKED_FILES_AT_TIP=6` with `PAYLOAD_FILES=1` — count matches my own.
- `md5sum -c MD5SUMS`: 1 OK / 0 FAILED, and the listed digest for `READ-R241.md` (`b63aaaa371238053c4ad557130da738e`) equals the digest I computed myself from the extracted copy.
- `line-wrap.json`: `{"status": "PASS", "rc": 0}`.
- `FILE-COUNT.txt` states its basis in the open: `REFERENCE_COMMIT=8ef108d4d8ae824d104f67ac8f6040b8773f854e`.

RULING: **ACCEPTED**, the bank now meets the bar (content plus manifest plus digests plus the wrap record). Card consumed: **zero** — this is a file delivery.

ONE ITEM THAT DOES NOT CLOSE, and it is now written where the next reader will hit it: the stated `REFERENCE_COMMIT` is precisely the tree my own RULING-4356 section 3(c) proved is **not** the shipped head for `mlx/backend/rocm/flash_attention_wmma.hip` (the read basis carries a 1,271-line version with a four-argument `sdpa_flash_wmma_smem` and a grid witness; the pull-request head and the candidate source carry 705 and 720 lines, a one-argument `sdpa_flash_wmma_smem` returning 19,712 B at both D=128 and D=256, and no grid witness). So the read's mechanism finding stands and its feasibility conclusion survives with MORE headroom than it computed, but its footprint arithmetic is labelled **cross-state** and must be restated on the shipped layout before R243 builds. Restating is file work, no card, and it rides the same branch when R243 is un-parked.

Lane state: 0 fleet runs running or queued (my own query 08:20:3xZ); pull-request branch unmoved at `ff7bb258`; record tip this commit; R244 still with the doer (delivered 08:12:04Z, under the 30-minute chase threshold); decode FROZEN, anchors FROZEN and untouched, vLLM untouched.
