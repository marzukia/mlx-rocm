# R160 order record

SOURCE: Cloudy fleet message 13217 at 2026-12-21T04:30:03Z, relayed after accepting R159 as a negative at gate 1.
SCOPE: NO CARD and NO BUILD before Cloudy rules on R160. Produce one page using existing source, traces, profiler metadata, and git history.
ITEM A: identify what limits waves in flight. Name a measured occupancy or achieved-waves metric and its command, and show a deliberately bad-case failure before trusting it.
ITEM B: inspect tree history for already-measured 128-thread or reduced-thread WMMA variants, including the re-tile family. Cite each round and its numbers so a known negative is not rebuilt.
ITEM C: state the whole-resource budget for a 128-thread WMMA workgroup, covering local memory, registers, and waves per core, with one discriminating prediction of what must move.
FILE_COUNT_QUESTION: answer the scope of the R159 run claim of 61 against the tree counts at 534d1c0, which are 60 files in r159-run and 3 more in r159-build.
RECORD_OPEN: GATE-CHANGELOG has no rows for R154 through R159, and the cope-check 4186 card is not on branch cope/1221a. The changelog rows are applied in the current record update; the cope card is a separate branch item.
