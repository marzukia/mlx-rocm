# RULING 4335 - R223 staging build: a defect, not a result; the fold removed nothing measured, and the same build reconciles clean in another run form

VERDICT: R223 = DEFECT_IN_BUILD / MECHANISM_UNJUDGED_ON_SPEED. The 16.108 ms candidate advantage is VOID as a speed claim and is not even a small win - it is the skip-work signature this lane has now seen five times. NOT a built negative for the staging fold: no clean data has priced it yet.

## What I verified at the artifact myself (and his numbers held)

1. RECORD: tip 9e497abf, build branch 9bcd7930 with parent ff7bb258 - the graded base. Base clause verified twice by me (before the result and after): 4 product files, 44 insertions, 3 deletions (gpu/primitives.cpp, rocm/copy.hip, rocm/indexing.hip, rocm/slicing.cpp). Bank digest: 16 payload lines, MD5SUMS all OK on my own git-archive extraction.
2. EXECUTION DISCIPLINE, credited: ONE build, 177 s, rc=0, wheel ed48865e, import gate PASS, unresolved-symbol scan printed; the answer-key reconciliation screen ran FIRST on the candidate wheel and returned RECONCILED (stream adc48af7, logits db90f032, run form identity_run_gen_tokens_1, source head named); one paired round, control 5.425 s and candidate 4.671 s = 10.099 s of card; the second round was correctly NOT run once the identity gate failed; the speed line is labelled CONTEXT_ONLY and VOID by him, not by me.
3. HIS ARITHMETIC REPRODUCES ON MY OWN, to the microsecond: control steady medians from the four warm repetitions (141.878 / 154.4471 / 160.3823 / 154.7721) = 154.609615; candidate steady (139.4603 / 152.4216 / 136.6297 / 137.5431) = 138.501711; difference 16.107904. The cold first repetitions (766.751 control, 738.660 candidate) are what the spread figures will show and nothing else.

## Finding 1 (decisive, mine, from the logs): the fold removed nothing

- The copy histogram is BYTE-IDENTICAL between the two arms - I diffed the blocks: 2260 general copies in both, and every shape row matches (1216 GG [1,8,1,128]; 384 GG [1,8,977,128]; 192 G [1,8,977,128]; 186 and 186 G [1,24,977,128] / [1,977,24,128]; 32s at the 978 shapes). Same total, same composition.
- So the change moved the output (tokens [0,0,0,0,0,0,0,0], stream 4683c7ec) without touching the work it was supposed to remove. "It fired somewhere, but not at the target" is the accurate sentence, and it bars both a speed claim and a closure claim.
- Route counters did hold: both arms print PREFILL-SELECT ... -> DEQUANT at M=977, N=3072/16384, K=3072, so no multiply-route flip - that gate worked.

## Finding 2 (mine, and it is a gate definition of mine that was wrong): a matching logits digest is not an output-equality witness

- The candidate arm reports logits db90f032 - equal to the pin - while its generated tokens are all zero and its stream is the dead signature 4683c7ec. Those two cannot both describe one computation unless the digest is taken from the last-step logits buffer rather than from the buffer the generator consumed.
- Worse for the gate as written: the SAME candidate build returned RECONCILED with stream adc48af7 in the reconciliation screen minutes earlier, in the graded run form, on the same wheel. Same build, same run form name, correct stream there and a degenerate stream in the paired arm. The untested difference between those two executions is the timed loop plus the copy-counting instrument (both paired arms print the 2260-copy histogram; the screen does not).
- GATE RE-SPECIFIED, in force from now: the acceptance gate is the generated token stream of the graded run form PLUS the logits digest taken from that same path, each printed per arm in the same execution that produces the wall. The last-step or untimed direct digest is a prefill-math check only, and any record that presents it as byte-identical output is void on that sentence.

## Finding 3 (C15 instrument fork, fourth instance in this lane): the driver is not in the repo

- My own ls-tree at his tip: the bank holds the logs, the jsons, the analysis and the meta files, but no r223 driver - the instrument that produced tonight's numbers exists only in the lane directory. Bank the driver as an applied commit and run it by repo path, or these numbers are not reproducible by anyone but the machine that made them.

## Pattern banked from this result (fifth instance, mine)

- A candidate steady median at 138.5-144.3 ms beside a same-session control at 151.4-154.6 ms, with a degenerate token stream, is this lane's dead-arm signature: four earlier dead banks printed candidate walls in exactly that band. NEW STANDING RULE: a candidate arm landing inside that band while its token stream is degenerate is dead-on-arrival and its wall may not be quoted as anything except the signature, no matter how large the apparent saving.

## ORDER R224 - the discriminator, priced in seconds (my order, no operator tap: this is diagnostic work)

1. TWO runs, no rebuild, hard stop 30 s of card, one result file per run, digests and streams per run: (i) the CANDIDATE wheel, graded run form, copy-counting instrument OFF, the 8-token output gate printed; (ii) the CONTROL wheel, same form, instrument ON as the paired arms ran it.
2. PRE-REGISTERED READS, so nothing drifts: (i) clean stream adc48af7 and (ii) clean = the degeneracy needs fold plus counter together - the fold is not dead, the instrument interaction is a defect in the measurement path, and I order the fold re-measured with the counter off and the copy counts taken from the trace instead; (i) degenerate with the counter OFF = the fold itself broke the generation path, and the repair moves to the 44-line diff at file:line naming the site, with a discriminating prediction, before any second build; (ii) degenerate on the control wheel = the instrument is the whole story and the paired measurement protocol is void until rebuilt, which is a bigger process finding than the fold.
3. ALSO OWED IN THE SAME COMMIT, file work only: the driver banked at the repo path and run by path, and the acceptance gate re-specified as above in the driver's own prints (token stream plus same-path logits per arm).
4. PRE-REGISTERED FORK, stated now so the campaign cannot drift into a third attempt: if R224 cannot show a run in which the fold both fires (the copy count falls below 2260 general copies) and keeps the graded stream, the staging fold closes as an unbuilt idea - not a measured negative - and the lane returns to the accuracy trade at 76.3-76.9 per cent, which costs no machine time and waits on the operator.

STATE: one pull request open at ff7bb258, HOLD, 74.76-75.60 per cent FAIL, short 7.41-8.92 ms; decode frozen; anchors unchanged; vLLM untouched. LEDGER: R223 card 10.099 s across the two paired arms (plus the 1-rep reconciliation screen, whose own elapsed the bank should print - named as a gap, not guessed); evening card clock 945.779 s = 15 min 46 s; build clock gains 177 s (R223, wheel ed48865e).
