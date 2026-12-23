# R263v2 screening bank under RULING-4388

Scope: the stopped v2 artifacts are graded against `briefs/r263v3.md` as far as their artifacts allow, under RULING-4388 and RULING-4389. The pre-bank record tip was `2840d926b8d4880907e12750ef623a63de4d8875`; Cloudy banked RULING-4388 and v3 at `c35ce46f93421e9a1cf3f4300bfb8ac863226d06`, then RULING-4389 at `183706aad334f114988a46353c5e9d9bbb8a0b41`. No new v2 attempt was started after Cloudy’s 2026-12-23T18:21:16Z message. The `s2-attempt3` resume began at 18:21:08Z, before that message, and reused the prior OFF-2 result.

## Attempt ledger

- Original `s1` directory `/var/tmp/r263v2-runs-20261223-s1`: START 2026-12-23T18:07:37Z; DONE 2026-12-23T18:09:24Z; status VOID_AS_EXECUTED; active_card_elapsed_s=17.722708901856095; wall_elapsed_s=107.72300929296762. ON-1 rc=1 and OFF-1 rc=1, both error `R255_IDENTITY_OR_CLOSURE_GATE`; failing source line `r263v2_probe.py:526` raises `NameError: name 'release_count' is not defined`; steady and cold outlier counts are NOT_EVALUABLE because no repetition records exist.
- `s1-attempt2` directory `/var/tmp/r263v2-runs-20261223-s1-attempt2`: START 2026-12-23T18:10:17Z; DONE 2026-12-23T18:12:20Z; session status COMPLETE; active_card_elapsed_s=33.384749844903126; wall_elapsed_s=123.38502072403207. ON-1 rc=0 and OFF-1 rc=0, identity=MATCH, 60 steady repetitions each; steady outliers=0 for each; cold outliers=1 for each. `release_call_counts=[]` and `cache_release_evidence=[]` for both, so the v3 switch-evidence witness is absent.
- `s2-attempt2` directory `/var/tmp/r263v2-runs-20261223-s2-attempt2`: START 2026-12-23T18:13:11Z; DONE=ABSENT; OFF-2 rc=0, identity=MATCH, phase elapsed_s=13.7126557698939, 60 steady repetitions; steady outliers=0 and cold outliers=1. ON-2 has no result or terminal record and rc=UNAVAILABLE; session active_card_elapsed_s=UNAVAILABLE. The last session line is the 90-second ON-2 launch sleep beginning 2026-12-23T18:13:28Z.
- `s2-attempt3` directory `/var/tmp/r263v2-runs-20261223-s2-attempt3`: START 2026-12-23T18:21:08Z; DONE=ABSENT; this is a resume of `s2-attempt2`, with OFF-2 skipped from the prior result rather than measured again. ON-2 has no result or terminal record and rc=UNAVAILABLE; session active_card_elapsed_s=UNAVAILABLE. The inherited OFF-2 outlier counts are steady=0 and cold=1 and are not counted twice. The last session line is the 90-second ON-2 launch sleep beginning 2026-12-23T18:21:08Z.

## v3 gates, in order

- V1 COMPLETENESS: FAIL. Four processes are required; ON-2 is missing, and the original failed processes and incomplete session records are itemised above. This is the first failure and prevents a v3 verdict.
- V2 SWITCH-EVIDENCED: FAIL. ON-1 and OFF-1 have no release-count or release-evidence fields. OFF-2 has 61 release-count records with value 1 and 61 evidence records, but the executed probe calls `mx.get_cache_memory()` at the release sites inside the timed region (`r263v2_probe.py:298-307`) and computes wall after snapshot and memory reads (`:478-498`); it does not provide the required once-per-repetition read immediately after the region timer closes, printed outside the region. No available process satisfies V2.
- V3 CONTENT: available ON-1, OFF-1, and OFF-2 streams match digest `adc48af7fc0a03dc` and report `stream_bank_match=true`; the full gate is not evaluable because ON-2 is absent.
- V4 CONTROL-OF-THE-CONTROL and V5 ROUND AGREEMENT: not evaluated after the V1 failure. ON same-state movement and the second round direction are unavailable.
- Outcome: SCREENING ONLY; no v3 read fires and no cause is named.

## Screening arithmetic, not a verdict

- Available round-1 paired contrast ON-1 minus OFF-1 = +11.354158053220047 ms; repetition-level difference SE=0.24253889578390095 ms; three-SE=0.7276166873517028 ms. This is one available pair, not the required pooled 82-repetition arm-group contrast and not a process-level ruler.
- Available OFF same-state movement OFF-1 minus OFF-2 = +0.07258773576923261 ms; repetition-level SE=0.13301212428494422 ms; three-SE=0.3990363728548326 ms. ON same-state movement is unavailable, so V4 is not satisfied.
- Build-mixing control: the OFF-2/OFF-1 comparison is a labelled side-by-side, not a pooled control. Executed probe witnesses are preserved in `EXECUTED-MD5.txt`; no cross-build contrast is used as a v3 gate.
- ON-1 plateau mean=130.6283685503664 ms, plateau SE=0.22662382713366427 ms; early-minus-plateau=-1.8443759888546936 ms with SE=0.6160179107211055 ms.
- OFF-1 plateau mean=119.27421049714634 ms, plateau SE=0.08641039835207924 ms; early-minus-plateau=-2.3054838975573517 ms with SE=0.7079614933295167 ms.
- OFF-2 plateau mean=119.20162276137711 ms, plateau SE=0.10112105746791036 ms; early-minus-plateau=-1.6148154601091278 ms with SE=0.5082321671696437 ms.
- Process-level spreads and the v3 both-rulers contrast cannot be computed from the available artifacts. The sent grade and anchors remain unchanged; PR #14 remains HOLD.
