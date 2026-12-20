# Packed-read and tiled-dequantisation design

Status: ZERO_CARD_CPU_READ_NO_GPU_NO_MODEL_LOAD. This is a design bank, not a build or a measured speed claim. R68 GPU work remains queued behind the R67 terminal.

The engine materialises a full-width weight array at `mlx/backend/rocm/quantized/qmm.hip:4280-4284`, allocates its device buffer at `:4324-4325`, and stores that array in `DequantCacheEntry` at `:4354-4367`. The cache entry itself holds `array weight` and its byte count at `:868-879`. The smallest general change is to let the multiply consume the packed form in 64x64 tiles instead of retaining a full-width dequantized copy for every tensor.

The mistral census has 219 cached entries totaling 13539213312 B. The packed tensor-data size is 4077395968 B; the container file is 4077480215 B, with an 84247 B header and length prefix. A 64x64 tile has 4096 elements, reads 2048 packed bytes, and produces 8192 bytes of F16. The model has 14336 MLP tiles and 32768 lm_head tiles, totaling 47104 tiles. Reading every tile once moves 96468992 B of packed input and produces 385875968 B of F16 tile output in total.

Expected resident full-width cache after the change is 0 B and 0 entries. The packed tensor data remains 4077395968 B. One tile has 10240 B of transient packed-input plus F16-output bytes; the final kernel's actual buffer count must be printed rather than assumed. The design removes the 13539213312 B full-width residency class while leaving packed weights resident.

Discriminating build prediction: PACKED_READ_CLASS_DELETE. On mistral, the packed-read build prints zero resident full-width cache entries and zero full-width cache bytes, prints 2048 B packed input and 8192 B F16 output per tile, preserves stream and logits checksums, and has zero allocation failures over 2 x 10 reps. Any full-width resident cache entry or nonzero full-width cache byte count means FLAG_ABSENT. Any stream or logits checksum move stops the build as an operator question.

Phi4-mini is unaffected because its 6.27 GiB set fits and remains on the attention lever. R68 is the BM=32 attention build after the R67 terminal. No PR, answer-key change, precision move in R67, or candidate merge is claimed.
