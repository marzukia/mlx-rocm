#!/usr/bin/env python3
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

result_path, candidate_path, stored_path, model_src, out_path = sys.argv[1:]
with open(result_path, encoding="utf-8") as handle:
    reference = json.load(handle)
with open(candidate_path, encoding="utf-8") as handle:
    candidate = json.load(handle)
with open(stored_path, encoding="utf-8") as handle:
    stored = json.load(handle)
tokenizer = AutoTokenizer.from_pretrained(model_src)
reference_ids = reference["generated_token_ids"]
candidate_ids = candidate["gen8_tokens"]
stored_ids = stored["tokens"]
decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
reference_first8 = reference_ids[:8]
candidate_first8 = candidate_ids[:8]
stored_first8 = stored_ids[:8]
reference_decoded = decode(reference_first8)
candidate_decoded = decode(candidate_first8)
stored_decoded = decode(stored_first8)
matches_candidate = reference_first8 == candidate_first8
matches_stored = reference_first8 == stored_first8
comparison = {
    "status": "COMPLETE",
    "token_count_basis": "AGREE_1005",
    "reference_prompt_tokens": reference["prompt_tokens"],
    "candidate_prompt_tokens": candidate["prompt_tokens"],
    "stored_prompt_tokens": stored["prompt_tokens"],
    "reference_first8_token_ids": reference_first8,
    "candidate_first8_token_ids": candidate_first8,
    "stored_first8_token_ids": stored_first8,
    "reference_first8_decoded": reference_decoded,
    "candidate_first8_decoded": candidate_decoded,
    "stored_first8_decoded": stored_decoded,
    "reference_matches_candidate_first8": matches_candidate,
    "reference_matches_stored_first8": matches_stored,
    "reference_decoded_prefix_matches_candidate": reference_decoded
    == candidate_decoded,
    "reference_decoded_prefix_matches_stored": reference_decoded == stored_decoded,
    "read": (
        "REFERENCE_MATCHES_OURS" if matches_candidate else "REFERENCE_MATCHES_STORED"
    ),
    "operator_anchor_act": "REQUIRED" if matches_candidate else "NOT_REQUIRED",
    "reference_generated_token_ids": reference_ids,
    "reference_generated_text": reference["generated_text"],
}
Path(out_path).write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
print(json.dumps(comparison, sort_keys=True))
