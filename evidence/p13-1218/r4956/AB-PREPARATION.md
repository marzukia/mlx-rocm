# R4956 packed/unpacked A/B preparation

STATUS: PREPARED; MEASUREMENT BATTERY NOT LAUNCHED.

- Source head: def837d62b47c7724a214c6cce86abdec73148cd.
- Branch: candidate/packed-unpacked-logits-prep.
- Deviation gate: do not launch until the operator deviation for cancelled run 4956 is recorded.
- Toggle: only MLX_ROCM_PACKED_WORD_OUTPUT; unpacked=0 and packed=1.
- Fixed protocol: one matched wheel; identical harness, weights, prompts, windows, device and environment; rotated arms; at least five processes per arm; prefill and decode together; path tracing and full-stream/logits hashes; frozen pins; 70/70/150.
- Delivery: raw payloads through webdrop; terminal card and manifest on the record branch; PR #23 unchanged; no merge or deploy.
