# Decode uplift battery — current PR head versus reverted wide-QMV head

All arms valid: True. Protocol: seven faces, three rotated pairs, six repetitions per arm, cold excluded.

Speeds are means of per-arm decode tok/s. Percentages use the frozen printed anchors. Exactness comparisons are diagnostic only; the exactness gate is unchanged.

- gemma-4-e4b: current 17.214 tok/s (15.97%); revert 50.295 tok/s (46.66%); revert margin to 80% -35.945 tok/s; paired revert-current -19524.433 ms; tokens_match=True; logits_match=True.
- llama31-8b: current 14.280 tok/s (13.74%); revert 70.606 tok/s (67.96%); revert margin to 80% -12.514 tok/s; paired revert-current -25809.207 ms; tokens_match=True; logits_match=False.
- nemotron-e4b: current 17.185 tok/s (18.00%); revert 50.300 tok/s (52.67%); revert margin to 80% -26.100 tok/s; paired revert-current -19575.630 ms; tokens_match=True; logits_match=True.
- qwen35-4b: current 43.260 tok/s (32.48%); revert 73.041 tok/s (54.84%); revert margin to 80% -33.519 tok/s; paired revert-current -4816.326 ms; tokens_match=True; logits_match=True.
- llama32-3b: current 54.282 tok/s (28.49%); revert 114.782 tok/s (60.25%); revert margin to 80% -37.618 tok/s; paired revert-current -4602.653 ms; tokens_match=True; logits_match=True.
- mistral-7b: current 14.837 tok/s (13.61%); revert 86.269 tok/s (79.15%); revert margin to 80% -0.931 tok/s; paired revert-current -16686.826 ms; tokens_match=True; logits_match=False.
- phi4-mini: current 45.661 tok/s (40.88%); revert 72.614 tok/s (65.01%); revert margin to 80% -16.746 tok/s; paired revert-current -4153.867 ms; tokens_match=True; logits_match=True.

Current head: 39a50e7d70a6e6586a6f3645ed914e8bd9369250; wheel MD5 b86f30ec5071bd42b29398f738d87a84.
Revert head: f0c806afb8a4c53d440a11841b0badb9c94580af; wheel MD5 5b57e1f4c33a2ee88befb481eb64d558.
No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is claimed.
