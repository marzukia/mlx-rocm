# R449 Mistral face evidence

- Raw evidence: rep00 JSON, log, and dot traces are in this directory. The requested five repetitions did not complete; there is no steady repetition after the cold exclusion.
- Dependency provenance: `PROVEN`; wheel MD5 `7561f76800808802b65e8e639e4d7b42`; tool MD5 `c48a40544d670424da01c5332619b56f`; resolved-model MD5 `acde1588158f72888e883e5d503cbf82`.
- Wall pair: uninstrumented 11.322892604706189 ms/step; instrumented 28.452150469335418 ms/step. Streams were bit-identical.
- Op coverage: 1.2323049001814883 with cap nodes=551 and launch equivalent=20370; this is outside the required band and stops the face.
- Floor-corrected partition coverage: 0.9619510069574634. The tracked per-run digest validates after the documented scrub regime.
- Floor-corrected matrix plus word-output ratio: 0.8710213494093961; small-op chain ratio: 0.06884471747356133; attention plus key-value ratio: -0.050224588805903005. The matrix plus word-output read fires; the other two reads do not.
- Signed rows are preserved, including KVSET floor-corrected value -1.7120295337989404 ms/step; no negative row was clipped.
