# R74 round-4 pad versus state audit

Status: NO_CARD_AUDIT. Round 4 at `c82716d2ae82d97e0afba777a7b354278e9a6a96` still emitted eight zero tokens after S staging returned to LDS. The surviving suspects are pad removal and state placement. No round-5 build is authorized.

- Candidate PAD constants at `flash_attention_wmma.hip:130-133` are `Q_PAD=DW`, `KV_PAD=DW`, `S_PAD=BLOCK_N`, and `P_PAD=BLOCK_N`. Board `6312ad6caa61cd0ac3103a50b44f91c49a9c48e5` uses `DW+4`, `DW+4`, `BLOCK_N+4`, and `BLOCK_N+4` at lines 129-132.
- Candidate state pointers at lines 183-188 place `V_global`, `m_arr`, `l_arr`, `wave_scale`, and `flag_sh` in global scratch. The board places the corresponding state in LDS.
- Round 4 places `S_sh` in LDS at line 184 and computes 49,152 B of dynamic LDS at D=128 in `sdpa_flash_wmma_smem` at line 623. The global scratch state remains present and the observed `scratch_bytes=17156` is unchanged.

Named discriminating change: restore only the board PAD values `Q_PAD=DW+4`, `KV_PAD=DW+4`, `S_PAD=BLOCK_N+4`, and `P_PAD=BLOCK_N+4`, while keeping S in LDS and every state object global. Update the host LDS formula to `BM*(DW+4)*sizeof(uint16_t) + BN*(DW+4)*sizeof(uint16_t) + BM*(BN+4)*sizeof(float)`, which predicts 51,200 B at D=128. Update `V_FLOATS` and the host `v_floats` calculation to use the restored padded V stride so the global V allocation covers the tile. Keep state placement and synchronization unchanged.

Prediction: if pad removal is the defect, this change produces nonzero phi4 tokens and the board checksums. If the stream remains all-zero, the next no-card audit targets state placement by moving only `m_arr`, `l_arr`, `wave_scale`, and `flag_sh` back to LDS while retaining the restored PAD values. No round-5 build until Cloudy rules on this audit.

No build, GPU run, PR, answer-key change, precision move, anchor change, or vLLM touch was made for this audit.
