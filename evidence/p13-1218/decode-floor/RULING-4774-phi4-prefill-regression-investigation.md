# RULING-4774 — phi4-mini prefill regression investigation

VERDICT: FAIL-WITH-FINDINGS / MATCHED-BUILD RERUN REQUIRED. The apparent phi4-mini prefill drop is not a valid matched-configuration regression measurement. No fix, decode pass, board change or merge is accepted by this ruling. Pull request #23 remains open and blocked; the published board remains 0/10 at or above the decode trigger.

## Evidence read this turn

- The banked board row at the record tip has phi4-mini prefill 8698.16 tok/s against the frozen 9609.1 tok/s pin, or 90.520028%. Its own metadata says `mixed_builds=true`, generation wheel 7561f76800808802b65e8e639e4d7b42 and prompt wheel 30e46526. The source row in `GRADED-NUMBERS.md` R309 row 20 says `state=REMOVED`, `region=prefill-region-B, UNAUTHORISED_REGION_CHANGE`, `process_count=1`, and `gate_status=UNRESOLVED_REGION_AND_YARDSTICK_ABSENT`. Its raw JSON has one source head, wheel MD5 30e465268d539206082cfb8a48d07702, and ten steady repetitions in one process.
- The latest diagnostic terminal, analysis and raw manifest fetched from the source links relayed to Jimmy has a different preflight: head 7d8c14679048234784af77bcd32516ef5c6daf56, wheel MD5 345db62691af5653df653d84b1d12b2f, packed word output absent with default 1, five independent processes, and a 2026-12-29 06:42–06:59 session. Its phi4-mini row is 5516.290405 tok/s, or 57.406941% of the same frozen pin. It is explicitly diagnostic, with `FAIL_C13 / EXACTNESS_BLOCKED`, no published row and no full-stream logits measurement in the speed round. The raw manifest lists the payload, but the latest raw payload is not banked at the record tip; the tracked Gate 13 raw bank is the earlier 2026-12-26 wheel.
- Arithmetic from those absolutes: 8698.16 − 5516.290405 = 3181.869595 tok/s and 90.520028 − 57.406941 = 33.113086 percentage points. This is an arithmetic comparison between unlike configurations, not a measured regression delta. The candidate's median prefill wall is 177.293059 ms against the board row's 112.4325 ms, also across different builds and regions.
- Source inspection: b07fa38027b379f4fd36a655d93be12dc6a49977 changes `MLX_ROCM_PACKED_WORD_OUTPUT` from default 0 to default 1 in `harness/f32_logits.py`; 7d8c14679048234784af77bcd32516ef5c6daf56 applies formatter changes. The packed default is the first controlled test suspect, not a diagnosed cause.
- Identifier scan: tree total 3076 pre-existing hits across the established families; staged-diff hit count 0. The pre-existing tree hits remain a branch content-scrub item; no authorship rewrite.

## Ruling

The operator's callout is correct that the presented numbers look wrong. The stale-number, mixed-build, wrong-denominator and unsourced-status cope classes are present. The apparent 33.113086-point drop cannot be called a code regression until one build, harness, prompt, window and region are held constant. The candidate also cannot be presented as merge-ready because exactness remains blocked and no valid pre-work baseline comparison exists.

Jimmy is ordered to run the matched-build A/B in `evidence/p13-1218/briefs/2026-12-29-phi4-prefill-regression.md`: same wheel, harness, weights, prompt, window and environment; packed word output off versus on; prefill and decode together; rotated arms with at least five processes per arm; full-stream and logits hashes; all raw payloads banked. The result must preserve decode and include the high-ROI decode and MTP work without changing anchors, gates, answer keys or precision. No duplicate launch, self-review, second open pull request, merge, deploy or vLLM change is authorized.

## Provenance

Operator msgIds 1587478127884636422 and 1587478357342162976 are banked verbatim in `operator-orders/2026-12-29.md`; priorities msgId 1587479359114055711 remains the work order. Sources read: the record-tip board manifest, R309 source row and raw JSON, the fetched diagnostic terminal, analysis and raw manifest, the source diff, the open pull-request state and checks, and the frozen pins. Cope classes checked inline: stale number, wrong denominator, mixed builds, unsourced status, regression named as a follow-up and skipped rollback.
