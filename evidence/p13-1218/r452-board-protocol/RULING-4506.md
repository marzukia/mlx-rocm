# RULING-4506 - llama32-3b prompt-identity failure on PR #23: root cause claimed proven, held for the four-fetch; deviation ask banked and routed to the operator with a recommendation

DATE: 2026-12-27 05:26Z. SOURCE: say from jimmy (link h8I4U_l3iZea, retrieved this turn, 6,000 bytes, quoted verbatim in section 5). RUN: inline driver 2026-12-27T04:55:12Z -> 05:06:32Z on Neon (11 min 20 s), PR #23 head 79920a1b, wheel libmlx.so sha f16dfeb4.

## 1. What I verified at source this turn

- **The banked source of the gate's "913107d2" is identified.** `evidence/p13-1218/r454-g10/raw/llama32-3b/sample0/` (log + `llama32-3b-unprofiled.json`): prompt_sha256 `913107d2dce66be9d38cb22edce4168530140319d50dfd447c401b300de1ff18`, prompt_tokens **1022**, repo_head `5708a002` (main), wheel_so_md5 `7561f76800808802b65e8e639e4d7b42`. The banked token count equals the current 1022, so the gate failure is a prompt-TEXT difference at equal token count, consistent with a date substitution and not a prompt-length change.
- **The run head is the lane's authoritative head.** GitHub API this turn: PR #23 is the ONLY open PR (count 1, ref `fix/jimmy-correctness-20261226`, head `79920a1b` = the run's head, API containment verified). Per the 12-01 rule that PR is the lane's authoritative base image, and the 12-26 operator order (banked `evidence/p13-1218/operator-orders/2026-12-26.md`) moved the lane to "open a PR with the fix that makes all the tests pass". The C22 off-branch void does not apply: the counting head in the current lane state is the authoritative PR head.
- **Wheel flag (not a kill):** the inline run's wheel `f16dfeb4` is NOT the banked r454-g10 wheel `7561f768`. The doer's "same wheel" is not relative to the banked run. The wheel does not render the prompt, so it does not bear on the identity gate; but the 6-face byte-identity claim is a cross-wheel claim, and it counts only after I read the per-face files (C1, C4: a doer's "done" is a claim, not a closure).

## 2. The root cause as claimed

The Llama-3.2 chat template renders the CURRENT DATE into the prompt. Controlled test as claimed: `date_string` pinned to 26 Dec 2026 reproduces `913107d2` exactly; 27 Dec 2026 gives `b1dff6df`. Model files (Dec 7), tokenizer 0.23.3, wheel all unchanged between the two pinned renders. This is a controlled discriminating comparison (C19): only the date moves, and the prompt sha moves exactly as claimed. If the two pinned renders are in the run log, the mechanism is closed and the failure is prompt-side (harness), not engine. Until the artifacts land, "proven" is a claim.

## 3. Face status

- **llama32-3b: UNJUDGED for this run.** A prompt-identity gate failure means the timed region is not the banked prompt; the face is not a valid measurement (C15). Unjudged, not failed. No score claim on this face until section 5 lands.
- **6/7 faces "complete, internally clean (bit-identical repeats, graded==fast), byte-identical to the banked run": HELD for the four-fetch** (per-face result files + the driver log, requested of jimmy this turn). The cross-wheel flag in section 1 applies to this claim.

## 4. The FAIL_C13/EXACTNESS_BLOCKED label

The emitting gate file has not been read. C15: read the call's own definition before naming it. The label is HELD; I do not adopt the doer's classification until I have read the gate that emits it.

## 5. The deviation ask - banked this turn (C10), routed to the operator (C16, C17)

Doer's ask, verbatim from the retrieved link: **"pin the template date or re-stage the answer key before any score claim"**, explicitly "needs op approval, do not count as a scored pass".

- **Pin the template date** (my recommendation): harness-side, minimal, reversible; restores the exact banked prompt (the banked run rendered the 26 Dec date) so there is no denominator change against the banked baseline. C17 applies regardless: the timed region's prompt text changes, so the operator's line naming it is required BEFORE any corrected figure on this face reaches him. Cost: one face re-run, minutes of GPU.
- **Re-stage the answer key**: the operator's act (12-08 register: gate change is his act; an answer-key re-stage carries the exhaustive proof package). Heavier.
- **Blocked work named (C16):** the llama32-3b score claim for this run. Nothing else: the gate 0b route test + R453c build (dispatch ticket 4635) is a different face/leg (phi4-mini wrapper-OFF) and is not blocked by this.

## 6. C20

Cope-check dispatched this turn on a fresh xhigh reviewer (dispatch ticket in the dispatch line); it audits section 2's mechanism, section 3's holds, the wheel flag, and this routing.
