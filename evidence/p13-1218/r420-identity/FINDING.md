# R420 identity opportunity and wall ablation
- Source and build: 3c663d83b2bc483b7b26eabaf19ca59b81b3f6aa on branch r420-identity-counter; build PASS in 178 s; wheel MD5 dc3b74cd5a4bbc397aeb2862e9ee13f5.
- Opportunity counter: 11,904 workgroups, 71,155 all-rows-identity chunks out of 101,184 chunks; fraction 0.7032238298545225; mean 8.5 chunks per workgroup. The counter is not a stage timer.
- Output gate: PASS against the shipped control; logits SHA256 db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 and stream SHA adc48af7fc0a03dc match.
- Wall ablation: off median 113.539287 ms; ablate median 109.296671 ms; median saving 4.242616 ms. Mean paired difference 3.6900006 ms with paired SE 0.2868471 ms. The ablate output hash differs intentionally; the off output matches the shipped control.
- Label: COST_PROBE_OUTPUT_INTENTIONALLY_WRONG. The wall is the ruler; this is not a product speed claim and carries no anchor percentage.
- Decision: opportunity is above the one-third stop line and the measured wall cost is above 2 ms. The rescale lever is alive for the next required gate; no additional build was started after this probe.
- RULING-4474 item 1 acceptance: PASS. Opportunity fraction 0.7032238298545225; rescale/barrier wall-ablation mean paired cost 3.6900006234645844 ms and median saving 4.242616007104516 ms, with COST_PROBE_OUTPUT_INTENTIONALLY_WRONG and no anchor percentage. The shipped-control output gate remains PASS.
- Counter instrument: the dequant counter block is UNRESOLVED under the R4474 probe fix and is not a cited input to this acceptance; the identity-workgroup counter and wall ablation are the load-bearing measurements.
