import hashlib
import json
import sys
from pathlib import Path

from mlx_lm.utils import load_tokenizer
sys.path.insert(0, "/var/tmp/r446-main/harness")
import run as R

model_dir, prompt_path, arm_sha, pin_sha, pin_tokens, arm_tokens = sys.argv[1:7]
stored_path = sys.argv[7] if len(sys.argv) > 7 else None
text = Path(prompt_path).read_text()
tokenizer = load_tokenizer(model_dir)
ids = R.encode(tokenizer, text, chat=True)
template = tokenizer.apply_chat_template(
    [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
)
independent_ids = tokenizer.encode([template])[0]
id_sha = hashlib.sha256((" ".join(map(str, ids)).encode())).hexdigest()
text_sha = hashlib.sha256(text.encode()).hexdigest()
result = {
    "model_dir": model_dir,
    "prompt_tokens_computed": len(ids),
    "prompt_tokens_pin_metadata": int(pin_tokens),
    "prompt_tokens_arm_record": int(arm_tokens),
    "prompt_text_sha256_computed": text_sha,
    "prompt_text_sha256_pin": pin_sha,
    "prompt_id_sha256_computed": id_sha,
    "prompt_id_sha256_arm_record": arm_sha,
    "pin_text_hash_matches": text_sha == pin_sha,
    "arm_id_hash_matches": id_sha == arm_sha,
    "token_count_matches_pin": len(ids) == int(pin_tokens),
    "token_count_matches_arm": len(ids) == int(arm_tokens),
    "independent_token_array_match": ids == independent_ids,
    "prompt_ids": ids,
    "digest_producers": {
        "pin_prompt_sha": "harness/run.py:353: sha256 of prompt text bytes",
        "arm_prompt_sha256": "r452_decode_probe.py:245-246: sha256 of space-joined token IDs",
    },
}
if stored_path:
    stored = json.loads(Path(stored_path).read_text())
    result["stored_prompt_ids_match"] = ids == stored["ids"]
    result["stored_prompt_sha256_match"] = id_sha == stored["prompt_sha256"]
print(json.dumps(result, sort_keys=True))
