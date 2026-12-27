# Date-pin fix for llama32-3b (Cloudy order, R453c lane)

## change
The inline probe pins the Llama-3.2 chat template date_string to the banked date 26 Dec 2026 for the llama32-3b face only. No engine wheel change, no answer key change, no repo harness change. The fix lives in the measurement probe; the raw unscrubbed files are retained on neon under /var/tmp.

## before and after prompt SHAs
- before (unpinned, 27 Dec 2026 render): 1022 tokens, sha b1dff6dfe32c1e92df50917e290c3dc9f0bf008f30d3a14b55c3c2602f3ab9e9, identity gate mismatch.
- after (pinned 26 Dec 2026): 1022 tokens, sha 913107d2dce66be9d38cb22edce4168530140319d50dfd447c401b300de1ff18, exact banked match, identity gate passes.

## proof
The pinned face run (same wheel f16dfeb4eec3503cc14065fdce52fbe26bd32ab1dd2235ee95e5b7d9faaf603c, same driver env) is byte-identical to the banked 12-26 run: status COMPLETE, all records equal, graded and fast streams e89829773fe70ce8, logits identical, bit-identical repeats. Artifacts in raw/llama32-3b/: date-pin-fix-probe.py, date-pin-fix.diff, date-pin-fix-run.log, llama32-3b-datepin.json.
