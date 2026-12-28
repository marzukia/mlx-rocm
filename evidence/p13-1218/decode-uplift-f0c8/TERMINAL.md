# RULING-4714 final-wheel decode-uplift terminal

VERDICT: FAIL-WITH-FINDINGS / HOLD. C13 remains FAIL_C13 / EXACTNESS_BLOCKED. No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is claimed.

## Provenance

- Pull-request final head: 6f7510fadf42fd6c2185566c7f0c732fc07bf274. Final wheel MD5: 23c5d178d906c00925044208dc6e97d0. Current control head: 39a50e7d70a6e6586a6f3645ed914e8bd9369250. Current control wheel MD5: b86f30ec5071bd42b29398f738d87a84.
- Actual driver and launcher snapshots are in scripts/. The five-process battery uses pairs 0 through 4 and five OS processes per arm. The hybrid bank uses five OS processes per arm. Both analyzers returned rc=0 and all arm validity checks passed.
- Original probe logs are retained outside the repository. RAW-LOG-MANIFEST.json records 94 logs and their byte counts and MD5s. The initial final-battery session log lacks a DONE line; the resume log and preserved per-run JSONs are retained as evidence of the interruption and continuation.
- RULING-4714 is the current terminal ruling for the final head. This bank does not rewrite RULING-4516 or RULING-4713.

## Five-process seven-face battery

- gemma-4-e4b: current median 17.192947 tok/s (15.948931%); final median 60.433231 tok/s (56.060511%), spread 0.113423 tok/s; full_streams_match=False; logits_match=False.
- llama31-8b: current median 14.294229 tok/s (13.757680%); final median 86.762464 tok/s (83.505740%), spread 0.165870 tok/s; full_streams_match=False; logits_match=False.
- nemotron-e4b: current median 17.194846 tok/s (18.005074%); final median 60.406621 tok/s (63.253006%), spread 0.077565 tok/s; full_streams_match=False; logits_match=False.
- qwen35-4b: current median 43.264413 tok/s (32.480790%); final median 94.797621 tok/s (71.169385%), spread 0.135430 tok/s; full_streams_match=True; logits_match=False.
- llama32-3b: current median 54.288629 tok/s (28.497968%); final median 148.856911 tok/s (78.140111%), spread 0.672848 tok/s; full_streams_match=False; logits_match=False.
- mistral-7b: current median 14.842577 tok/s (13.617043%); final median 92.005758 tok/s (84.408952%), spread 0.353908 tok/s; full_streams_match=True; logits_match=False.
- phi4-mini: current median 45.599601 tok/s (40.823277%); final median 89.239405 tok/s (79.892037%), spread 0.136868 tok/s; full_streams_match=True; logits_match=False.

Only llama31-8b and mistral-7b exceed the 80% line. The final mean and median remain diagnostic speed rows, not a gate pass. No MTP rows are present.

## Five-process hybrid evidence

- phi4-mini: hybrid median 91.559681 tok/s (81.969276%), spread 0.148929; full-off median 74.098668 tok/s (66.337214%), spread 0.045181; paired full-off-minus-hybrid median 1312.444936 ms; full_streams_match=True; logits_match=False.
- gemma-4-e4b: hybrid median 59.182912 tok/s (54.900660%), spread 0.101562; full-off median 49.487438 tok/s (45.906714%), spread 0.111851; paired full-off-minus-hybrid median 1688.939724 ms; full_streams_match=False; logits_match=False.

Phi4-mini full 512-token streams match across arms, but its logits hashes differ: hybrid 84b883eeb91365d5908537f3fb0bf49005ecb425af8da4e51089ecb0154f7a60 versus full-off db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4. Gemma-4-e4b full streams differ: hybrid 0c83261ffb2cc63e versus full-off 5f937d2cbbf616a7; its logits hashes also differ: hybrid ccf51c2f12ab6b6d5736c9892328a50d33f19c5ed73531f309e4f432db14b818 versus full-off 60d21dde88772e34b7df2c608233627166a728e06fd8826bcd02ce3409015fbe.

## GATE0b control

The final-wheel wrapper-OFF GATE0b pair completed with rc=0, valid=true, complete=true, stream_bank_match=true, and matching output gates. Untreated median 91.578538 tok/s; opt-out median 76.041313 tok/s. The opt-out-minus-untreated median decode wall difference is 1140.121221 ms. This confirms the wide route as a diagnostic lever; it does not clear C13.

## Parity finding

The packed path is not bit-exact against the dequantized float32 reference. With bf16 scales and biases, the dequantize reference rounds in bf16 while the wide QMV kernel accumulates in float32. The dtype-variant probe found no matched-dtype call with identical logits. The preserved log records a maximum absolute difference of 0.09898757934570312 on the sampled phi4-mini projection and unequal values in every sampled row. This is an engine parity defect, not a reason to tune the gate.

## Disposition

The exactness gate remains FAIL_C13 / EXACTNESS_BLOCKED. The speed uplift is real but the current final head is not merge-ready. A fresh peer review is required after this bank is pushed. No merge, gate, anchor, answer-key, board-row, deploy, or vLLM change is made.
