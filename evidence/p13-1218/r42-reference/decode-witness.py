import json
import sys
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)
from mlx_lm.utils import load_tokenizer

model_dir, cold_path, routed_path, reference_path, out_path = sys.argv[1:]
cold = json.loads(Path(cold_path).read_text())["generated_token_ids"]
routed = json.loads(Path(routed_path).read_text())["generated_token_ids"]
reference = [
    int(line.split()[1])
    for line in Path(reference_path).read_text().splitlines()
    if line.startswith("R42_TOKEN ")
]
tok = load_tokenizer(model_dir)


def decode(ids):
    return tok.decode([ids])[0]


first = next(i for i, (a, b) in enumerate(zip(cold, routed)) if a != b)
start = max(0, first - 4)
end = min(len(cold), first + 13)
segments = {
    "cold": decode(cold[start:end]),
    "routed": decode(routed[start:end]),
    "reference": decode(reference[start:end]),
}
result = {
    "device": str(mx.default_device()),
    "tokenizer": str(model_dir),
    "first_divergence_index_0based": first,
    "segment_start_0based": start,
    "segment_end_exclusive": end,
    "cold_ids": cold[start:end],
    "routed_ids": routed[start:end],
    "reference_ids": reference[start:end],
    "segments": segments,
    "full_text": {
        "cold": decode(cold),
        "routed": decode(routed),
        "reference": decode(reference),
    },
    "reference_token_count": len(reference),
}
Path(out_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(
    json.dumps(
        {k: v for k, v in result.items() if k != "full_text"}, indent=2, sort_keys=True
    )
)
