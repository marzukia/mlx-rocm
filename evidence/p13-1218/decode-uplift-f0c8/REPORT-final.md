# Final decode uplift battery — current PR head versus final head

All arms valid: True. Protocol: seven faces, three rotated pairs, six repetitions per arm, cold excluded.

Speeds are means of per-arm decode tok/s. Percentages use the frozen printed anchors. Exactness comparisons are diagnostic only; the exactness gate is unchanged.

- gemma-4-e4b: current 17.214 tok/s (15.97%); final 60.456 tok/s (56.08%); final margin to 80% -25.784 tok/s; paired final-current -21232.133 ms; tokens_match=True; logits_match=False.
- llama31-8b: current 14.280 tok/s (13.74%); final 86.797 tok/s (83.54%); final margin to 80% 3.677 tok/s; paired final-current -27029.840 ms; tokens_match=True; logits_match=False.
- nemotron-e4b: current 17.185 tok/s (18.00%); final 60.395 tok/s (63.24%); final margin to 80% -16.005 tok/s; paired final-current -21273.769 ms; tokens_match=True; logits_match=False.
- qwen35-4b: current 43.260 tok/s (32.48%); final 94.769 tok/s (71.15%); final margin to 80% -11.791 tok/s; paired final-current -6420.380 ms; tokens_match=True; logits_match=False.
- llama32-3b: current 54.282 tok/s (28.49%); final 148.742 tok/s (78.08%); final margin to 80% -3.658 tok/s; paired final-current -5545.479 ms; tokens_match=True; logits_match=False.
- mistral-7b: current 14.837 tok/s (13.61%); final 91.881 tok/s (84.29%); final margin to 80% 4.681 tok/s; paired final-current -16898.528 ms; tokens_match=True; logits_match=False.
- phi4-mini: current 45.661 tok/s (40.88%); final 89.250 tok/s (79.90%); final margin to 80% -0.110 tok/s; paired final-current -5465.567 ms; tokens_match=True; logits_match=False.

Current head: 39a50e7d70a6e6586a6f3645ed914e8bd9369250; wheel MD5 b86f30ec5071bd42b29398f738d87a84.
Final head: 6f7510fadf42fd6c2185566c7f0c732fc07bf274; wheel MD5 23c5d178d906c00925044208dc6e97d0.
No gate, anchor, answer-key, board-row, merge, deploy, or vLLM change is claimed.
