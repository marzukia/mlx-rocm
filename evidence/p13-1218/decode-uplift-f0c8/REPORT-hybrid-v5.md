# Five-process hybrid decode evidence

All arm validity checks: True. Each arm has five OS processes; values are medians and spreads across per-process steady medians.

Speeds use the frozen printed anchors. Full-stream and logits comparisons are diagnostic; the exactness gate is unchanged.

- phi4-mini: hybrid median 91.559681 tok/s (81.969276%), spread 0.148929; full-off median 74.098668 tok/s (66.337214%), spread 0.045181; paired full-off-hybrid median 1312.444936 ms; full_streams_match=True; logits_match=False.
- gemma-4-e4b: hybrid median 59.182912 tok/s (54.900660%), spread 0.101562; full-off median 49.487438 tok/s (45.906714%), spread 0.111851; paired full-off-hybrid median 1688.939724 ms; full_streams_match=False; logits_match=False.

Head: 6f7510fadf42fd6c2185566c7f0c732fc07bf274; wheel MD5 23c5d178d906c00925044208dc6e97d0.
No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is claimed.
