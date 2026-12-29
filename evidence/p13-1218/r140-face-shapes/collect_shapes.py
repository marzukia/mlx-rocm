#!/usr/bin/env python3
# fmt: off
# isort: skip_file
import json
import struct
import sys
from pathlib import Path

HOME = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "llama32-3b": HOME
    / ".cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/config.json",
    "phi4-mini": HOME / "models/Phi-4-mini-instruct-q8full/config.json",
    "mistral-7b": HOME
    / ".cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5/config.json",
    "llama31-8b": HOME
    / ".cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2/config.json",
    "gemma-4-e4b": HOME / "models/gemma-4-e4b-it-4bit/config.json",
    "qwen35-4b": HOME / "models/Qwen3.5-4B-4bit/config.json",
    "nemotron-e4b": HOME / "models/Nemotron-3.5-Bolt-E4B-4bit/config.json",
}
GGUFS = {
    "llama32-3b": HOME
    / ".cache/huggingface/hub/models--lmstudio-community--Llama-3.2-3B-Instruct-GGUF/snapshots/c91307b5cf18c8106b1f8a6218c26ae4dbfee472/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    "phi4-mini": HOME
    / ".cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf",
    "mistral-7b": HOME
    / ".cache/huggingface/hub/models--bartowski--Mistral-7B-Instruct-v0.3-GGUF/snapshots/61fd4167fff3ab01ee1cfe0da183fa27a944db48/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
    "llama31-8b": HOME
    / ".cache/huggingface/hub/models--bartowski--Meta-Llama-3.1-8B-Instruct-GGUF/snapshots/bf5b95e96dac0462e2a09145ec66cae9a3f12067/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    "gemma-4-e4b": HOME
    / ".cache/huggingface/hub/models--unsloth--gemma-4-E4B-it-GGUF/snapshots/bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q4_K_M.gguf",
    "qwen35-4b": HOME
    / ".cache/huggingface/hub/models--unsloth--Qwen3.5-4B-GGUF/snapshots/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf",
    "nemotron-e4b": HOME
    / ".cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/snapshots/f42033d1f1cbbb6c01610ee05d33644e7a611f49/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf",
}
PROMPTS = {
    "llama32-3b": 1021,
    "phi4-mini": 978,
    "mistral-7b": 1077,
    "llama31-8b": 1021,
    "gemma-4-e4b": 982,
    "qwen35-4b": 1005,
    "nemotron-e4b": 982,
}


def find_value(value, name):
    if isinstance(value, dict):
        if name in value:
            return value[name]
        for child in value.values():
            found = find_value(child, name)
            if found is not None:
                return found
    return None


def config_shape(path):
    data = json.loads(path.read_text())
    text = (
        data.get("text_config") if isinstance(data.get("text_config"), dict) else data
    )
    layers = find_value(text, "num_hidden_layers") or find_value(text, "num_layers")
    hidden = find_value(text, "hidden_size") or find_value(text, "embedding_length")
    query = find_value(text, "num_attention_heads") or find_value(
        text, "attention_head_count"
    )
    kv = find_value(text, "num_key_value_heads")
    vocab = find_value(text, "vocab_size")
    tied = data.get("tie_word_embeddings")
    if tied is None:
        tied = find_value(text, "tie_word_embeddings")
    if tied is None:
        tied = find_value(text, "tie_embeddings")
    head_dim = find_value(text, "head_dim")
    if head_dim is None and hidden and query:
        head_dim = hidden // query
    return {
        "layers": layers,
        "hidden": hidden,
        "query_heads": query,
        "kv_heads": kv,
        "head_width": head_dim,
        "vocab": vocab,
        "tied_embeddings": tied,
        "source": str(path).replace(str(HOME), "<HOME>"),
    }


class GGUFReader:
    def __init__(self, path):
        self.handle = path.open("rb")
        self.metadata = {}
        self.tensor_names = []

    def read(self, size):
        data = self.handle.read(size)
        if len(data) != size:
            raise ValueError("short GGUF read")
        return data

    def unpack(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        size = self.unpack("<Q")
        return self.read(size).decode("utf-8", errors="replace")

    def value(self, kind):
        formats = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<?",
            10: "<Q",
            11: "<q",
            12: "<d",
        }
        if kind == 8:
            return self.string()
        if kind == 9:
            element_kind = self.unpack("<I")
            count = self.unpack("<Q")
            for _ in range(count):
                self.value(element_kind)
            return {"array_kind": element_kind, "array_length": count}
        if kind in formats:
            return self.unpack(formats[kind])
        raise ValueError(f"unsupported GGUF value kind {kind}")

    def read_header(self):
        if self.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        self.unpack("<I")
        tensor_count = self.unpack("<Q")
        metadata_count = self.unpack("<Q")
        for _ in range(metadata_count):
            key = self.string()
            kind = self.unpack("<I")
            self.metadata[key] = self.value(kind)
        for _ in range(tensor_count):
            self.tensor_names.append(self.string())
            dimensions = self.unpack("<I")
            for _ in range(dimensions):
                self.unpack("<Q")
            self.unpack("<I")
            self.unpack("<Q")
        self.handle.close()


def gguf_shape(path):
    reader = GGUFReader(path)
    reader.read_header()
    metadata = reader.metadata
    architecture = metadata.get("general.architecture")
    prefixes = [architecture, "llama", "phi3", "gemma4", "qwen35", "qwen3", "mistral"]

    def meta(suffix):
        for prefix in prefixes:
            if not prefix:
                continue
            key = f"{prefix}.{suffix}"
            if key in metadata:
                return metadata[key]
        return None

    layers = meta("attention.layer_count") or meta("layer_count")
    hidden = meta("embedding_length")
    query = meta("attention.head_count")
    kv = meta("attention.head_count_kv")
    vocab_info = metadata.get("tokenizer.ggml.tokens")
    vocab = vocab_info.get("array_length") if isinstance(vocab_info, dict) else None
    head_dim = meta("attention.head_dim") or meta("head_dim")
    names = reader.tensor_names
    block_indices = [
        int(name.split(".")[1])
        for name in names
        if name.startswith("blk.")
        and len(name.split(".")) > 2
        and name.split(".")[1].isdigit()
    ]
    if layers is None and block_indices:
        layers = max(block_indices) + 1
    embed = any("embed_tokens" in name or "token_embd" in name for name in names)
    output = any(
        name == "output.weight"
        or name.endswith(("/output.weight", "/lm_head.weight"))
        or name == "lm_head.weight"
        for name in names
    )
    tied = not output if embed else None
    return {
        "layers": layers,
        "hidden": hidden,
        "query_heads": query,
        "kv_heads": kv,
        "head_width": head_dim,
        "hidden_div_query": hidden // query if hidden and query else None,
        "vocab": vocab,
        "tied_embeddings": tied,
        "source": str(path).replace(str(HOME), "<HOME>"),
        "architecture": architecture,
        "tensor_count": len(names),
    }


def tied_from_weights(config_path):
    directory = config_path.parent
    indexes = list(directory.rglob("*.safetensors.index.json"))
    if not indexes:
        return None
    data = json.loads(indexes[0].read_text())
    keys = list(data.get("weight_map", {}).keys())
    embed = any(
        key.endswith(("embed_tokens.weight", "token_embd.weight")) for key in keys
    )
    output = any(key.endswith(("lm_head.weight", "output.weight")) for key in keys)
    if not embed:
        return None
    return not output


rows = []
for face in CONFIGS:  # noqa: PLC0206
    config = config_shape(CONFIGS[face])
    gguf = gguf_shape(GGUFS[face])
    tied = config["tied_embeddings"]
    if tied is None:
        tied = tied_from_weights(CONFIGS[face])
    if tied is None:
        tied = gguf["tied_embeddings"]
    row = {
        "face": face,
        "layers": config["layers"],
        "hidden": config["hidden"],
        "query_heads": config["query_heads"],
        "kv_heads": config["kv_heads"],
        "head_width": config["head_width"],
        "vocab": config["vocab"],
        "tied_embeddings": tied,
        "graded_prompt_tokens": PROMPTS[face],
        "config_source": config["source"],
        "gguf_source": gguf["source"],
        "gguf_crosscheck": gguf,
    }
    rows.append(row)

(OUT / "shapes.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
lines = []
for row in rows:
    tied = (
        "yes"
        if row["tied_embeddings"] is True
        else "no" if row["tied_embeddings"] is False else "unknown"
    )
    lines.append(
        f"face={row['face']} layers={row['layers']} hidden={row['hidden']} "
        f"query_heads={row['query_heads']} kv_heads={row['kv_heads']} "
        f"head_width={row['head_width']} vocab={row['vocab']} "
        f"tied_embeddings={tied} graded_prompt_tokens={row['graded_prompt_tokens']} "
        f"config_source={row['config_source']} gguf_source={row['gguf_source']}"
    )
(OUT / "shapes.txt").write_text("\n".join(lines) + "\n")
print(json.dumps(rows, indent=2, sort_keys=True))
