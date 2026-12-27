# COPE-4506 - adversarial audit of RULING-4506 (llama32-3b prompt-identity failure on PR #23)

DATE: 2026-12-27 ~06:10Z. AUDITOR: fresh xhigh reviewer (cope-check, run 4644). TARGET: RULING-4506 at 391666ca on candidate/r242-repeat-control. Every statement in the ruling was treated as an unconfirmed data point and re-derived from source read this run.

## VERDICT: WEAK

The direction is right (the root cause holds, the 6-face claim holds, the UNJUDGED and the label hold), but two load-bearing assertions are unsupported or stale: the cross-wheel flag is a misread (the doer's wheel matches the banked 12-26 inline run's wheel, not r454-g10's), and the C22 head check is stale (the PR head moved from the run's head to a new commit after the ruling was written).

## PER ASSERTION

### 1. The doer root-cause claim (the Llama-3.2 chat template renders the current date; controlled date-pin test 26 Dec -> 913107d2, 27 Dec -> b1dff6df; model files Dec 7, tokenizer 0.23.3, wheel unchanged)

- **The date mechanism is confirmed.** The Llama-3.2-3B-Instruct-4bit tokenizer_config.json (on the box, snapshot 7f0dc925) chat_template renders `date_string`, which defaults to `strftime_now("%d %b %Y")` (the current date) when not pinned, and the system message renders "Today Date: " + date_string. So the template renders the current date.
- **The controlled comparison is confirmed.** Two runs on the SAME wheel (libmlx.so md5 c9d6ea24 = sha256 f16dfeb4), same venv (/var/tmp/jimmy-inline-venv), same probe, same model: the 12-26 run (2026-12-26T16:32:35Z) rendered llama32-3b prompt sha 913107d2 (1022 tokens); the 12-27 rerun (2026-12-27T04:55:12Z) rendered b1dff6df (1022 tokens). Only the date differs. The prompt sha moves exactly as the date claim. This is a controlled discriminating comparison (C19).
- **The explicit pin-test artifact was not found** (no date_string-pinned render artifact on the box or banked on the branch). But the two-date natural comparison (the 12-26 run is effectively "date pinned to 26 Dec 2026" via strftime_now; the 12-27 run is "date pinned to 27 Dec 2026") plus the chat-template read establish the mechanism. The doer's phrasing "pinning date_string to 26 Dec 2026 reproduces 913107d2 exactly" is supported by the two-date comparison, not by a separate pin artifact.
- **Model files Dec 7: confirmed.** The model snapshot files (config.json, model.safetensors) are dated Dec 7 06:11-06:13.
- **Tokenizer 0.23.3: not verified.** tokenizer_config.json has tokenizer_version: None; "0.23.3" is presumably the transformers version, not the tokenizer version. Minor; does not affect the ruling.
- **Wheel unchanged: confirmed.** Both runs record the same wheel (libmlx.so md5 c9d6ea24).
- **Follows? YES.** The mechanism is closed: the chat template renders the current date; the two-date controlled comparison (same wheel) shows the prompt sha moves exactly as the date claim. The failure is prompt-side (harness), not engine.

### 2. The 6/7-face byte-identity claim across different wheel digests (inline run wheel f16dfeb4 vs banked r454-g10 wheel_so_md5 7561f768)

- **The doer's comparison target is the banked 12-26 inline run, not r454-g10.** The doer's terminal says "byte-identical to the banked 2026-12-26 run." The doer's 6-face data matches the banked 12-26 inline run (jimmy-correctness-20261226, wheel c9d6ea24), not r454-g10 (wheel 7561f768). Verified: all 6 faces (gemma-4-e4b, llama31-8b, mistral-7b, nemotron-e4b, phi4-mini, qwen35-4b) are IDENTICAL between the 12-27 doer run and the 12-26 banked inline run on prompt SHA, prompt tokens, stream digests, pin status, bit-identity flag, all-paths-match, digest-changed flag, and wheel md5.
- **The doer's wheel matches the banked 12-26 inline run's wheel.** The doer's wheel (libmlx.so md5 c9d6ea24 = sha256 f16dfeb4) is the SAME as the banked 12-26 inline run's wheel (c9d6ea24). So the doer's "same wheel" claim is correct relative to the banked 12-26 inline run.
- **The ruling's cross-wheel flag is a misread.** The ruling compared the doer's wheel (f16dfeb4) against r454-g10's wheel (7561f768) and declared the 6-face claim a "cross-wheel claim." But the doer's comparison target is the banked 12-26 inline run (wheel c9d6ea24 = f16dfeb4), not r454-g10. So the 6-face byte-identity claim is a SAME-wheel claim (relative to the banked 12-26 inline run), and it holds.
- **The doer's per-face files are NOT yet banked on the branch.** They are on the box (jimmy's inline worktree evidence/p13-1218/jimmy-correctness-20261227-inline-rerun/ and /tmp/jimmy-inline-bank-20261226/), not on candidate/r242-repeat-control. The four-fetch is done (I read the per-face files), but the evidence is not yet banked on the branch.
- **Follows? YES (the 6-face claim holds), but the ruling's cross-wheel flag is a misread.** The 6-face byte-identity claim is a same-wheel claim and holds. The cross-wheel flag (cope class 7/3: comparing against the wrong banked reference) is a finding.

### 3. llama32-3b UNJUDGED (prompt-identity gate failure, not a valid measurement per C15)

- **Confirmed.** The 12-27 rerun's llama32-3b raw log shows "INLINE_ERROR RuntimeError: prompt identity mismatch tokens=1022 sha=b1dff6df... vs banked 913107d2...". The prompt-identity gate failed: the timed region's prompt (b1dff6df, the 27 Dec date) is not the banked prompt (913107d2, the 26 Dec date). So the face is not a valid measurement (C15). Unjudged, not failed.
- **Follows? YES.** The UNJUDGED ruling is correct.

### 4. The FAIL_C13/EXACTNESS_BLOCKED label (the emitting gate not read)

- **The label is hardcoded in the finalize script.** /tmp/jimmy_inline_finalize.py line 208: `'c13': 'FAIL_C13 / EXACTNESS_BLOCKED'`. The doer's explanation is correct: the label is a hardcoded bank-time field, emitted at bank time; the measured inputs are the per-face pin booleans and bit-identity flags in the face JSONs.
- **The ruling's HELD is correct.** The ruling correctly held the label (did not adopt the doer's classification until reading the gate that emits it). The gate that emits it is the hardcoded c13 field in the finalize script.
- **Follows? YES.** The HELD is correct.

### 5. The C22 head check (PR #23 is the ONLY open PR, ref fix/jimmy-correctness-20261226, head 79920a1b = the run head; the 12-01 one-PR rule + the 12-26 operator order make the PR head the authoritative counting head)

- **The 12-01 one-PR rule is banked.** ~/AGENTS.md line 222: "12-01: one PR only, repo-wide; that PR is the authoritative base image."
- **The 12-26 operator order pointer is WRONG.** The ruling cites "the 12-26 operator order (banked evidence/p13-1218/operator-orders/2026-12-26.md)" as the source for "open a PR with the fix that makes all the tests pass." But that file is only 13 lines and contains ONE order: "Use the strict board anything that fails fails." The phrase "open a PR with the fix that makes all the tests pass" appears NOWHERE in the banked operator-orders files. The ruling's pointer is to a file that does not contain the order.
- **The PR head moved.** The live GitHub API (this run) shows PR #23 head = 39a50e7d70a6e6586a6f3645ed914e8bd9369250, NOT 79920a1b. The PR commits are 9b04fa19 -> 79920a1b -> 39a50e7d (head). The doer pushed a new commit (39a50e7d) to the PR after the run (pushed_at 2026-12-27T05:21:56Z). So the PR head is now 39a50e7d, which is ahead of the run's head (79920a1b).
- **The C22 head check is stale.** The ruling claims "head 79920a1b = the run's head, API containment verified." But the live API shows the PR head = 39a50e7d ≠ 79920a1b. The "authoritative counting head" (the PR head) is now 39a50e7d, and the run was executed on 79920a1b (which is now behind the PR head). The timing is tight (the ruling commit is 05:21:55Z, the PR push is 05:21:56Z), so the ruling's API read may have been before the push. But as of now, the C22 head check is stale.
- **Follows? NO (stale).** The C22 head check is stale (cope class 2: stale number / moving head). The PR head moved from the run's head to a new commit after the ruling was written. The 12-26 operator order pointer is also wrong (the file does not contain the order).

### 6. The deviation-ask routing (C10 banked verbatim with link h8I4U_l3iZea, C16 cost computed, C17 op line required before corrected figures)

- **The section 5 verbatim quote matches the doer's say body.** The doer's say to cloudy (/tmp/jimmy-say-cloudy.json) begins "GATE DEVIATION ask (needs op approval, do not count as a scored pass)" and ends "Ask: pin the template date or re-stage the answer key before any score claim." The section 5 quote ("pin the template date or re-stage the answer key before any score claim", explicitly "needs op approval, do not count as a scored pass") matches. No drift.
- **The say link (h8I4U_l3iZea) returns "Not found"** on all endpoints (the public record host and the hall-monitor API, with and without the agent key). The link may have expired. But the say payload is available in /tmp/jimmy-say-cloudy.json, and the key lines match.
- **Follows? YES.** The deviation-ask routing is verified (no drift).

## COPES FOUND

1. **The cross-wheel flag is a misread (cope class 7/3: comparing against the wrong banked reference).** The ruling compared the doer's wheel (f16dfeb4) against r454-g10's wheel (7561f768) and declared the 6-face claim a "cross-wheel claim." But the doer's comparison target is the banked 12-26 inline run (wheel c9d6ea24 = f16dfeb4), not r454-g10. The 6-face byte-identity claim is a SAME-wheel claim (relative to the banked 12-26 inline run), and it holds. The doer's "same wheel" claim is correct.

2. **The C22 head check is stale (cope class 2: stale number / moving head).** The ruling claims the PR head = 79920a1b (the run's head), API containment verified. But the live API shows the PR head = 39a50e7d (a new commit pushed at 05:21:56Z, ahead of the run's head). The doer pushed a new commit to the PR after the run. The "authoritative counting head" (the PR head) is now 39a50e7d, and the run was executed on 79920a1b (which is now behind).

3. **The 12-26 operator order pointer is wrong (cope class 7: the gate that does not exist).** The ruling cites "the 12-26 operator order (banked evidence/p13-1218/operator-orders/2026-12-26.md)" as the source for "open a PR with the fix that makes all the tests pass." But that file is only 13 lines and contains ONE order: "Use the strict board anything that fails fails." The phrase appears nowhere in the banked operator-orders files. The ruling's pointer is to a file that does not contain the order.

## REFUTED BY EXAMPLE

- **The doer's "same wheel" claim is refuted by the ruling's cross-wheel flag, but the doer is correct.** The doer's wheel (c9d6ea24 = f16dfeb4) matches the banked 12-26 inline run's wheel (c9d6ea24). The ruling's cross-wheel flag (comparing against r454-g10's 7561f768) is a misread. The doer's "same wheel" claim is correct relative to the banked 12-26 inline run.

## THE GAP

- **The doer's per-face files are not yet banked on the branch.** They are on the box (jimmy's inline worktree and /tmp), not on candidate/r242-repeat-control. The four-fetch is done (I read the per-face files), but the evidence is not yet banked on the branch.
- **The explicit date-pin test artifact was not found.** The doer's phrasing "pinning date_string to 26 Dec 2026 reproduces 913107d2 exactly" is supported by the two-date natural comparison (the 12-26 run is effectively "date pinned to 26 Dec 2026" via strftime_now), not by a separate pin artifact.
- **The say link (h8I4U_l3iZea) returns "Not found."** The link may have expired. But the say payload is available in /tmp/jimmy-say-cloudy.json, and the key lines match.

## CHEAPEST NEXT TEST

- **Bank the doer's per-face files on the branch.** Copy evidence/p13-1218/jimmy-correctness-20261227-inline-rerun/ from jimmy's inline worktree to candidate/r242-repeat-control. Expected: the 6-face byte-identity claim is banked on the branch, and the four-fetch is closed.
- **Re-verify the C22 head check against the live API.** The PR head is now 39a50e7d (not 79920a1b). The "authoritative counting head" is now 39a50e7d. The run was executed on 79920a1b (which is now behind). Expected: the C22 head check is updated to reflect the new PR head, or the run is re-executed on 39a50e7d.

## THE PREPARE-FAILURES NOTE (item 5 of the brief)

- **The prepare failures 4637/4641/4642 (fsck timeout + mirror lock contention, the prepare bare-fetch from GitHub adding 400M of packs) were cleared by two repacks.** The second repack left 2 packs (the 809M pack at 05:58:11Z and the 166M pack at 05:58:07Z). A third 8K pack was added at 06:03:09Z (after the second repack). The mirror fsck is clean: 28.3s, rc=0 (matches the brief's 28.5s). Verified by my own read 2026-12-27 ~06:0xZ.

## SOURCE READ THIS RUN

- RULING-4506.md (the target).
- evidence/p13-1218/r454-g10/raw/llama32-3b/sample0..4 (the banked r454-g10 artifacts: prompt_sha256 913107d2, prompt_tokens 1022, repo_head 5708a002, wheel_so_md5 7561f768).
- evidence/p13-1218/r454-g10/scripts/r454_g10_probe.py (the wheel_so_md5 is the MD5 of libmlx.so).
- /tmp/jimmy-inline-bank-20261226/clean/*.json (the banked 12-26 inline run: 6-face data, wheel c9d6ea24).
- /tmp/jimmy-inline-bank-20261226/raw/session.log (the 12-26 run: 2026-12-26T16:32:35Z, venv /var/tmp/jimmy-inline-venv).
- /srv/fleetwork/work/inline-correctness/evidence/p13-1218/jimmy-correctness-20261227-inline-rerun/ (the 12-27 doer rerun: TERMINAL.md, INTEGRITY.json, RAW-SOURCES.json, raw/*.json).
- /tmp/jimmy_inline_finalize.py (the c13 label is hardcoded; the wheel md5/sha256).
- /tmp/jimmy_inline_probe.py (the inline probe: the face config, the pin booleans).
- /tmp/jimmy-say-cloudy.json (the doer's say to cloudy: the deviation ask).
- The Llama-3.2-3B-Instruct-4bit tokenizer_config.json (on the box, snapshot 7f0dc925: the chat_template renders date_string = strftime_now).
- The live GitHub API (PR #23: head 39a50e7d, commits 9b04fa19 -> 79920a1b -> 39a50e7d).
- ~/AGENTS.md line 222 (the 12-01 one-PR rule).
- evidence/p13-1218/operator-orders/2026-12-26.md (the 12-26 operator order: only "Use the strict board anything that fails fails").
- /srv/fleetwork/mlx-rocm.git (the mirror: 3 packs, fsck 28.3s rc=0).
