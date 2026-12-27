# 80% decode floor, ROUND 1 (data)

## board wheel rebuild (brief step 1)
- START 2026-12-27T10:57:00Z, DONE rc=0; tree head 5708a002 (main); venv python 3.14.8; same CMAKE_ARGS as the R453c candidate build. Raw log: board-build.log.
- Resulting wheel version 0.32.3.dev20261227+5708a002; libmlx.so md5 d8806df4c69ca198c3c94381d1788bf5; sha256 200ee58bba5d51568e8bc3e962d4a86aeffc889c19971bda37b91b48bb3e1b06 (stamps in this directory).
- DEVIATION NOTE: the rebuilt board .so md5 differs from the banked board wheel 7561f76800808802b65e8e639e4d7b42; the board arm of the paired protocol uses the rebuilt wheel d8806df4.

## measurement (brief step 2)
- Five unmeasured faces on the candidate wheel at board protocol: paired board vs candidate wheels, 3 rotated pairs x 5 steady reps (6 reps, cold excluded), one result file per run, per-run wheel stamps, session START/DONE. 30/30 arms rc=0, 0 failures. Session 2026-12-27T11:02:48Z to 11:27:01Z on the card box.
- Frozen prompt ids frozen per face and verified against the banked SHAs (gemma 313a3374, llama31 1e07be4a, nemotron 313a3374, qwen35 c0bbac32, llama32 913107d2 with the date pin); passed to the probe via R140_PROMPT_JSON so both arms read identical prompts.

## per-face results (candidate wheel, graded lane ruler)
- gemma-4-e4b: candidate 60.39 lane / 60.51 gen tok/s; 80 line 86.24; margin -25.85 tok/s (56.02% of anchor); paired diff -1706.74 ms (3-SE 16.02).
- llama31-8b: candidate 86.85 lane / 87.04 gen; 80 line 83.12; margin +3.73 tok/s (83.59%); paired diff -1215.46 ms (3-SE 30.96). PASSES the floor on the candidate wheel.
- nemotron-e4b: candidate 60.30 lane / 60.41 gen; 80 line 76.40; margin -16.10 tok/s (63.14%); paired diff -1699.14 ms (3-SE 9.19).
- qwen35-4b: candidate 94.72 lane / 94.90 gen; 80 line 106.56; margin -11.84 tok/s (71.11%); paired diff -1606.23 ms (3-SE 1.62).
- llama32-3b: candidate 148.57 lane / 148.89 gen; 80 line 152.40; margin -3.83 tok/s (77.99%); paired diff -941.67 ms (3-SE 15.93).

## faces already measured on the candidate wheel (R453c gate 2, same candidate wheel 258678ea)
- mistral-7b: 91.86 lane / 92.17 gen vs line 87.2: PASS.
- phi4-mini: 89.33 lane / 89.51 gen vs line 89.36: MARGINAL miss of 0.03 tok/s on the graded lane ruler (gen basis passes).

## round-2 scope
Faces under 80% on the candidate wheel: gemma-4-e4b, nemotron-e4b, qwen35-4b, llama32-3b, phi4-mini (marginal). llama31-8b and mistral-7b pass.

Artifacts: raw/ holds the 30 per-run result files, session.log and round1-analysis.json; board build stamps and log are in this directory. Raw unscrubbed files retained on the card box under /var/tmp/r453c-floor/.

## scrub note (r446 regime)
60 raw files carried private-network SSH env values (180 private-address occurrences) and this report named the card box hostname twice. All scrubbed content-only; post-scrub private-address hits in this directory: 0; post-scrub hostname hits: 0. No measurement value changed; raw pre-scrub content retained in git history and on the card box under /var/tmp/r453c-floor/.
