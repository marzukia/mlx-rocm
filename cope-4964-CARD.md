VERDICT: BROKEN

THE QUESTION
Do the R4960 stream-pin correction card and its delivery satisfy byte-exact reconciliation without hiding the failed targeted-test gate?

PER ASSERTION
1. FOLLOWS: NO AS WRITTEN. The measured A/B and banked test totals follow, but the unqualified method-difference count and the reference comparison do not.
   Sources read: 82600f5c13c62fee0bca57fcb4088ceb76592422:evidence/p13-1218/r4960-stream-pin/{R4960-STREAM-PIN-CARD.md,MANIFEST.json,llama32/driver.log,llama32/*/llama32-3b-unprofiled.json,llama32/*/probe.log,tests/*}; raw archive downloaded from https://drop.junkyard.sh/r4960-stream-pin-694.tar.gz.
   Recomputed from absolutes: MANIFEST file hashes 124/124 match. Driver has ARM=10/10, WA rc=0=10/10 and DONE=1/1. JSON denominator is 10 processes: prompt=10/10, one-token=10/10, stream=10/10, stream_bank_match=10/10. Arm denominator is 5: unpacked logits 11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369 match the banked anchor 5/5; packed logits 18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035 differ from that anchor 5/5. Both arms therefore have no claimed performance pass in the card/manifest.
   Targeted tests are FAIL as banked: each arm has 47 methods, 18 PASS, 2 SKIP, 27 FAIL and exit-code file 27 (denominator 47 methods per arm). Status+exit-code comparison differs in 3/47 methods (test_gather_qmm_global_scale, test_qqmm, test_qqmv); PASS/FAIL/SKIP status alone differs in 2/47; complete summary rows, including failure/error counts, differ in 5/47 (those three plus test_fp_qmv and test_qmv_wide). Thus “three method results differ” needs its comparison definition and is not byte-exact as an unqualified full-row claim.
   The A/B JSON has no reference-logits output. The launch manifest names a reference but does not measure a reference hash; performance_pass=false is a label, not a reference comparison. The assertion that both arms do not match the reference is therefore CANNOT TELL from the supplied raw evidence.
2. FOLLOWS: NO. First-command ls-remote readbacks of origin, box and /srv/fleetwork/mlx-rocm.git give repeat=82600f5c13c62fee0bca57fcb4088ceb76592422 and packed=694dea533dadbf85f78741a58a9a1698efb0a610 on all three, but candidate/r4960-llama32-correction is 9840e1000a7ae93946573daac06cf3e2ccde7461 on origin and box and 694dea533dadbf85f78741a58a9a1698efb0a610 on the bare mirror. Candidate readbacks matching the assertion: 8/9. GitHub PR API read: PR #23 is the only open PR, open at head 1aea7c32ca6caf222461c09082c18c3a3a0e1d02. Lineage read: 9840e100 is an ancestor of 694dea53; the bare mirror is ahead, not merely stale. Additional ref observation outside the four assertions: main is a68409628a769bb6d9ee3f14f82cfd6a63b69f55 on origin and b5251cb7736bb3e554ecbe60f6ca7377ef0d1 on box/bare.
3. FOLLOWS: YES FOR THE ASSERTED FIGURES; BYTE-EXACT ONLY AFTER THE DOCUMENTED SCRUB. Sources: downloaded raw archive (MD5 8d95ae615fbf656337867eb912716576), extracted archive JSON/probe logs, and the record at 82600f5c. Independent archive recomputation gives prompt=10/10, stream_bank_match=10/10, token=10/10, stream=10/10; unpacked logits=11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369 and packed logits=18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035. The archive has 21 files; one is byte-identical before scrubbing and 20 differ, but replacing /home/andryo with <HOME> makes 21/21 files byte-identical to the scrubbed record files.
4. FOLLOWS: NO FOR THE “EVIDENCE-ONLY” LABEL; THE OTHER LISTED FACTS FOLLOW. Sources: /var/tmp/r4956/r4960-launch-manifest.json fetched read-only from box; git diff/stat for def837d62b47c7724a214c6cce86abdec73148cd..014db58db0a5f6a09f41905e1b43116f18d16023, 014db58..9840e100 and 694dea53^..694dea53. The manifest names llama.cpp f10ff3b and wheel 8f1f22252fe18a7e2eb4ee9416dc5497. The launch-head diff contains only three evidence files (54 insertions), supporting the zero-code-diff note. The 9840e100 diff adds four .r4960 harness files. However 694dea53 changes .r4960/r4960_reference_runner.py by one line (banked_stream_sha 203d43225919e3bd -> 6ae9e4d22c4670b9), so it is a harness-code correction, not evidence-only as written.

COPES FOUND
- Ref reconciliation mismatch: bare candidate/r4960-llama32-correction=694dea53 versus asserted 9840e100; 1/1 correction ref differs.
- Wrong denominator / unqualified comparison: 3/47 status+rc differences, 2/47 status-only differences, 5/47 full-row differences.
- Unsupported reference comparison / self-graded label: no reference logits output; performance_pass=false is not a measurement.
- Clearing label: 694dea53 is called evidence-only although it changes one harness code line.
- Additional delivery mismatch: main differs between origin and box/bare (1/1 main ref).

REFUTED BY EXAMPLE
RULING-4808 at evidence/p13-1218/decode-floor/RULING-4808-run-4948-driver-terminal-adjudication.md is the known adjudication example: completed driver counts and rc=0 did not produce a performance pass while exactness and gates failed (lines 8-16). The frozen anchors and launch manifest identify llama.cpp f10ff3b, but no reference A/B output is present to refute the packed mismatch numerically. Last-known-good def837d62 and launch head 014db58 establish code identity only, not a pass.

THE GAP
No raw reference-logits payload or reference comparison hash was delivered for the Llama32 A/B. Local targeted runner invocations could not execute tests because python3 lacks mlx.core (both import gates rc=3); python3 also lacks pytest. These local environment failures do not convert the banked targeted tests into passes: both banked arms remain FAIL at exit 27.

DRY MODE DELIBERATE BAD CASES
The new equality checks were run with DRY cases: good control 82600f5c=82600f5c PASS; deliberate bad remote 694dea53 versus expected 9840e100 FAIL; deliberate bad test denominator 5 versus 3 FAIL. Nonzero results detect the bad cases.

AUDIT GATES
ruff check: PASS rc=0. ruff format --check: PASS rc=0 (3717 files already formatted). Targeted tests: FAIL as banked (packed exit 27, 27 failures; unpacked exit 27, 27 failures); local runner attempts FAIL at import rc=3 for both arms because mlx.core is absent.

CHEAPEST NEXT TEST
Run the existing llama.cpp f10ff3b reference probe once with the frozen 1021-token prompt and bank its logits SHA plus the two A/B hashes. Expected if the card’s reference claim is true: one reference hash equals the unpacked 11488effc18021fd02ef0f455953fe01cd63274f57dedd3deada6ded307f1369 and the packed 18baa846ecce826b4fbf4ecc80e09a7dafd1c96d92bcbdd3ac578238b4248035 differs; any other result keeps the reference claim unsupported. Separately, after an authorized fast-forward of candidate/r4960-llama32-correction, repeat the three ls-remote readbacks; 9840e100 is an ancestor of 694dea53, so no history rewrite is needed.

DELIVERY
Audit record head: 82600f5c13c62fee0bca57fcb4088ceb76592422. This card is banked on a fresh cope branch off that head; no audited source or evidence file is changed, no box push, merge, deploy, PR or history rewrite is performed.
