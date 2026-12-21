# R170 GAP 1 control baseline

Cloudy named this accepted set from measurements already banked on 2026-12-21. It applies to flag-off control arms on wheels 3c4975f2878b4c9d4e5cfd0b78f4a7b8 and d673edeaeae294fa9144e516dd30063d. The accepted set is `r168-family (3c4975f2, d673edeae)`.

- min: 150.610740 ms; source: `r162-build-paired-control.json`.
- second value: 150.818961 ms; source: `r167-round1-control.json`.
- median: 151.244800 ms; source: `r164-phi4-control.json`.
- fourth value: 151.910400 ms; source: `r168-round2-control.json`.
- max: 152.253067 ms; source: `r167-round2-control.json`.
- shipping line: 151.137750 ms; reference only, not an additional median in the five-value set.

The analyzer gates future control arms against min 150.610740 and max 152.253067 ms. A control median outside that range rejects the wheel; it is not a candidate failure.
