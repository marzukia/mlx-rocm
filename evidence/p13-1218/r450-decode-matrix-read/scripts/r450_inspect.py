import json
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1])
config_path = root / "config.json"
config = json.loads(config_path.read_text()) if config_path.exists() else {}
print(
    json.dumps(
        {
            "model_dir": str(root),
            "config": {
                k: config.get(k)
                for k in (
                    "architectures",
                    "model_type",
                    "hidden_size",
                    "vocab_size",
                    "num_hidden_layers",
                    "tie_word_embeddings",
                )
            },
        },
        sort_keys=True,
    )
)
for path in sorted(root.rglob("*.safetensors")):
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
    rows = []
    for key, value in header.items():
        if key == "__metadata__":
            continue
        if any(token in key for token in ("lm_head", "embed_tokens")):
            rows.append(
                {"key": key, "shape": value.get("shape"), "dtype": value.get("dtype")}
            )
    print(json.dumps({"file": str(path), "entries": rows}, sort_keys=True))
