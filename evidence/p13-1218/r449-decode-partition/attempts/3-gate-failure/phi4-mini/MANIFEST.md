# R449 Phi4 face evidence

- Raw evidence: five per-run JSON files and their logs and dot traces are in this directory; rep00 is the cold exclusion.
- Dependency provenance: `PROVEN` in every JSON; wheel MD5 `7561f76800808802b65e8e639e4d7b42`; tool MD5 `c48a40544d670424da01c5332619b56f`; resolved-model MD5 `882fee55379591b462e5fbed58068d9b`.
- Steady uninstrumented wall: four repetitions, median 13.476345350500196 ms/step, spread 0.011932632575433644 ms/step.
- Battery comparison: the R446 battery median is 7047.1751218428835 ms over 511 decode tokens, or 13.790949357813862 ms/step. The R449 median is 0.31460400731366533 ms/step below it, outside the face's own spread; the derived reproduction gate fails.
- Op coverage: 0.9963407661520869 in every repetition, inside the required band. Floor-corrected partition coverage ranges from 0.9651452978423292 to 0.9657210841677172.
- Stream identity: bit-identical instrumented and uninstrumented streams in all five repetitions. All five tracked per-run digests validate after the documented scrub regime.
- Floor-corrected ratios are medians over the four steady repetitions: matrix plus word-output 0.8119877886569586; small-op chain 0.13685641269655652; attention plus key-value -0.03234718635055056. The matrix plus word-output read fires; the other two reads do not.
- Signed rows are preserved, including KVSET floor-corrected values below zero; no negative row was clipped.
