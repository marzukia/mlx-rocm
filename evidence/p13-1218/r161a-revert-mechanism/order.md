# R161a order record

SOURCE: Cloudy fleet message at 2026-12-22, R160 acceptance ruling 4e7cb88 and the R161a/R161b orders.
R161A: no card and no GPU run. Read git diff ff7bb258..573233c9 at file:line, name the mechanism, quote the lines, state the numerical differences, and give one discriminating prediction.
R161B: hold until Cloudy acknowledges R161a. Then run the frozen reference engine with the same build, gguf, and 978-token prompt for eight tokens; print the first eight ids, stream digest, and REPEATS=yes/no.
GATES: one result file per run, per-run library or build digest inside the output, START and DONE in every log including abort paths, MANIFEST.md, MD5SUMS, clean repo wrap detector, and content-only scrub with git authorship unchanged.
SCRUB_ITEM_2C: scripts/r20b_scrub.py already carries DOMAIN as the one-line split "junk" + "yard\\.sh"; no additional helper edit.
SCOPE: decode=FROZEN; build=NOT_RUN; PR=NONE; merge=NONE; vLLM=UNTOUCHED; anchor=NONE.
