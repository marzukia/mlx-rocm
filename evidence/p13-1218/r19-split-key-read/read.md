# R19 split-key no-card read

STATUS: SHIPPED_CONTROL_SOURCE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; PRICED_MEMBER_IDENTIFIED; MEASURED_CANDIDATE=NONE.

## Provenance and source sites

- Source: `mlx/backend/rocm/flash_attention_wmma.hip` at branch head `4ff8c982db4315b55ec9031ab97ca130be7fe296`; the flag-off path retains the shipped BM=64, BN=64, DW=64 loop. Host grid and scratch allocation are at `:915-964`; the K/V loop is at `:439-741`; final normalization and LSE output are at `:749-792`.
- Reference combine evidence: `evidence/p13-1218/reference-source/fattn-common.cuh:1252-1293` reads float partial O and float2 m/l metadata and writes the normalized result; allocations are at `:1590-1592`, and the combine launch is at `:1683-1691`.
- Banked inputs: phi4 qL=978, H=24, D=128, 31 WMMA layers per rep, 384 shipped workgroups, 768 split workgroups, current attention 27.72 ms/pass, reference 9.444851 ms/pass, and approximately 1.79 TB/s. No new measurement was performed.

## Member and concurrency requirements

- Name: config-driven SPLIT_KEY with `split_count=2`. The host adds a split dimension so the grid rises from 384 to 768 workgroups; each workgroup retains the shipped 64-row M and 64-column chunk loop and processes a disjoint K range. The two halves execute concurrently, not serially.
- The combine pass reads both partial O tensors and both float2 online-softmax states, rescales to a common maximum, and writes the final output. A config-driven split count is required; no phi4-only branch is permitted.
- The launcher print, not arithmetic, must prove dynamic_smem <=16384 B and blocks_per_CU=4. Any miss stops the member before a wall run. No source change or build is proposed by this read.

## Byte and scratch pricing

- Float partial O per workgroup: 64*128*4 = 32768 B. Float2 m/l metadata per workgroup: 8 B. Total partial state per workgroup: 32776 B.
- At 768 workgroups: 25171968 B/layer; at 31 layers: 780331008 B. Padded final bf16 output: 6291456 B/layer.
- Combine read plus final write: 31463424 B/layer; 975366144 B/pass; 0.544897287 ms at 1.79 TB/s. Including the split partial O/meta writes gives 56635392 B/layer; 1755697152 B/pass; 0.980836398 ms. The latter is the conservative combine cost used below.
- Shipped scratch is 384*16384 = 6291456 B/layer. Split scratch is 768*16384 = 12582912 B/layer. Extra scratch is 6291456 B/layer; 195035136 B/pass; bandwidth-equivalent 0.108958177 ms. This allocation is reported separately and is not double-counted in the combine traffic cost.

## Ceiling and verdict

- Linear block scaling gives an ideal main-kernel time of 27.72/2 = 13.860 ms. Adding the conservative 0.980836398 ms combine cost gives 14.840836398 ms and a priced saving of 12.879163602 ms, which clears the 8 ms member bar.
- Reference parity gives 9.444851 + 0.980836398 = 10.425687398 ms and a saving of 17.294312602 ms. This is 0.505687398 ms below the 17.80 ms gate need. The lower-bound combine model gives 17.730251713 ms, still 0.069748287 ms below that need.
- `PRICED_CEILING=12.879163602_MS >= 8_MS`; `REFERENCE_PARITY_SAVING=17.294312602_MS`; `GATE_NEED_SHORTFALL=0.505687398_MS`; `MEASURED_CANDIDATE=NONE`; `BUILD_PROPOSAL=SPLIT_KEY_CONFIG_DRIVEN; NO_CARD_NO_BUILD`.
- The member is a build candidate because its priced saving exceeds 8 ms, not because the 17.80 ms gate need is already covered. No build, card run, anchor percentage, PR, or merge is authorised by this read.
