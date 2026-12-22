# Matrix emulation provenance

MODEL_METADATA=down_proj QuantizedLinear; packed weight shape (3072,2048) uint32; dequantized shape (3072,8192); scales and biases shape (3072,128) bfloat16; group_size=64; bits=8; mode=affine.
INPUT_SOURCE=capture_down_input.py captured the first layer down-projection input during the frozen 978-token prompt and saved the last position as raw/input.npy with shape (1,8192) float32.
EMULATION_SOURCE=emulate.py dequantizes the full weight and each packed K chunk on CPU in float64, computes the single-pass reference and four partials, and writes raw/reference.npy, raw/candidate.npy, raw/partials.npy, and raw/result.json.
RESULT=EMULATION_PASS with zero changed elements and zero chunk errors; the negative mean-merge control failed as intended. Git authorship is unchanged; no GPU card, PR, merge, anchor change, board relabel, decode, or vLLM operation was started for this bank.
