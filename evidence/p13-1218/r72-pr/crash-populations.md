# Crash populations

Definition: the population is the measured `*-run.rc` files in the named banks. Dry runs and preflight subdirectories are excluded. A failed process has nonzero rc. `malloc_positive` is a separate count of processes whose log prints malloc_failures greater than zero; it is not a process-death count. The legacy 10/20 and 8/20 aggregates are not used.

| battery | attempt | face | arm | wheel md5 | processes | rc_failed | malloc_positive |
|---|---|---|---|---|---:|---:|---:|
| R72 G3 | 2 (late preflight; corroborating) | llama31-8b | board | 7f741814096164ab1883328c11882965 | 4 | 3 | 3 |
| R72 G3 | 2 (late preflight; corroborating) | llama31-8b | candidate | 6552c32444b5a7a4edced958511af1e9 | 4 | 0 | 0 |
| R72 G3 | 2 (late preflight; corroborating) | mistral-7b | board | 7f741814096164ab1883328c11882965 | 4 | 2 | 2 |
| R72 G3 | 2 (late preflight; corroborating) | mistral-7b | candidate | 6552c32444b5a7a4edced958511af1e9 | 4 | 0 | 0 |
| R72 G3 | 2 (late preflight; corroborating) | phi4-mini | board | 7f741814096164ab1883328c11882965 | 4 | 0 | 0 |
| R72 G3 | 2 (late preflight; corroborating) | phi4-mini | candidate | 6552c32444b5a7a4edced958511af1e9 | 4 | 0 | 0 |
| R72 G3 | 3 (canonical) | llama31-8b | board | 7f741814096164ab1883328c11882965 | 4 | 1 | 1 |
| R72 G3 | 3 (canonical) | llama31-8b | candidate | 6552c32444b5a7a4edced958511af1e9 | 4 | 0 | 0 |
| R72 G3 | 3 (canonical) | mistral-7b | board | 7f741814096164ab1883328c11882965 | 4 | 3 | 3 |
| R72 G3 | 3 (canonical) | mistral-7b | candidate | 6552c32444b5a7a4edced958511af1e9 | 4 | 0 | 0 |
| R72 G3 | 3 (canonical) | phi4-mini | board | 7f741814096164ab1883328c11882965 | 4 | 0 | 0 |
| R72 G3 | 3 (canonical) | phi4-mini | candidate | 6552c32444b5a7a4edced958511af1e9 | 4 | 0 | 0 |
| R72 G4 | 1 | llama31-8b | board | 7f741814096164ab1883328c11882965 | 2 | 1 | 1 |
| R72 G4 | 1 | llama31-8b | candidate | 6552c32444b5a7a4edced958511af1e9 | 2 | 0 | 0 |
| R72 G4 | 1 | mistral-7b | board | 7f741814096164ab1883328c11882965 | 2 | 1 | 1 |
| R72 G4 | 1 | mistral-7b | candidate | 6552c32444b5a7a4edced958511af1e9 | 2 | 0 | 0 |
| R72 G4 | 1 | phi4-mini | board | 7f741814096164ab1883328c11882965 | 2 | 0 | 0 |
| R72 G4 | 1 | phi4-mini | candidate | 6552c32444b5a7a4edced958511af1e9 | 2 | 0 | 0 |
| R72 G5 | 2 | llama31-8b | board | 7f741814096164ab1883328c11882965 | 2 | 0 | 1 |
| R72 G5 | 2 | llama31-8b | candidate | 6552c32444b5a7a4edced958511af1e9 | 2 | 0 | 0 |
| R72 G5 | 2 | mistral-7b | board | 7f741814096164ab1883328c11882965 | 2 | 1 | 1 |
| R72 G5 | 2 | mistral-7b | candidate | 6552c32444b5a7a4edced958511af1e9 | 2 | 0 | 0 |
| R72 G5 | 2 | phi4-mini | board | 7f741814096164ab1883328c11882965 | 2 | 0 | 0 |
| R72 G5 | 2 | phi4-mini | candidate | 6552c32444b5a7a4edced958511af1e9 | 2 | 0 | 0 |

Canonical total (G3 attempt 3, G4 attempt 1, G5 attempt 2): processes=48; rc_failed=7/48; malloc_positive=8/48. Board: processes=24; rc_failed=7/24; malloc_positive=8/24. Candidate: processes=24; rc_failed=0/24; malloc_positive=0/24.

All enumerated banks including corroborating G3 attempt 2: processes=72; rc_failed=12/72; malloc_positive=13/72. Board: processes=36; rc_failed=12/36; malloc_positive=13/36. Candidate: processes=36; rc_failed=0/36; malloc_positive=0/36.

G3 attempt 2 is corroborating late-preflight evidence and is not included in the canonical total. Its rows remain visible so the population difference is auditable. The rc and malloc counts are reported separately; no cross-bank death-rate aggregate is claimed.
