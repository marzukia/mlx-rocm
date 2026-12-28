# Five-process decode uplift battery

All arm validity checks: True. Each arm has five OS processes; values are medians and spreads across per-process steady medians.

Speeds use the frozen printed anchors. Full-stream and logits comparisons are diagnostic; the exactness gate is unchanged.

- gemma-4-e4b: current median 17.192947 tok/s (15.948931%); final median 60.433231 tok/s (56.060511%), spread 0.113423 tok/s; paired final-current median -21265.674456 ms; full_streams_match=False; logits_match=False.
- llama31-8b: current median 14.294229 tok/s (13.757680%); final median 86.762464 tok/s (83.505740%), spread 0.165870 tok/s; paired final-current median -26992.049802 ms; full_streams_match=False; logits_match=False.
- nemotron-e4b: current median 17.194846 tok/s (18.005074%); final median 60.406621 tok/s (63.253006%), spread 0.077565 tok/s; paired final-current median -21253.289112 ms; full_streams_match=False; logits_match=False.
- qwen35-4b: current median 43.264413 tok/s (32.480790%); final median 94.797621 tok/s (71.169385%), spread 0.135430 tok/s; paired final-current median -6419.146644 ms; full_streams_match=True; logits_match=False.
- llama32-3b: current median 54.288629 tok/s (28.497968%); final median 148.856911 tok/s (78.140111%), spread 0.672848 tok/s; paired final-current median -5544.139247 ms; full_streams_match=False; logits_match=False.
- mistral-7b: current median 14.842577 tok/s (13.617043%); final median 92.005758 tok/s (84.408952%), spread 0.353908 tok/s; paired final-current median -16896.363411 ms; full_streams_match=True; logits_match=False.
- phi4-mini: current median 45.599601 tok/s (40.823277%); final median 89.239405 tok/s (79.892037%), spread 0.136868 tok/s; paired final-current median -5484.274800 ms; full_streams_match=True; logits_match=False.

Current head: 39a50e7d70a6e6586a6f3645ed914e8bd9369250; wheel MD5 b86f30ec5071bd42b29398f738d87a84.
Final head: 6f7510fadf42fd6c2185566c7f0c732fc07bf274; wheel MD5 23c5d178d906c00925044208dc6e97d0.
No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is claimed.
