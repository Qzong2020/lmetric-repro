"""Verify existing Qwen2.5-14B BF16 files against a pinned official revision.

Reads weights without loading the model or allocating NPU memory. Never writes
to the shared model directory. The report includes whole-file SHA256 checks.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import urllib.request


def remote_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "lmetric-model-integrity"})
    with urllib.request.urlopen(request, timeout=60) as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/models/Qwen2.5-14B-Instruct"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    api = "https://huggingface.co/api/models/Qwen/Qwen2.5-14B-Instruct"
    revision = remote_json(api)["sha"]
    official = remote_json(f"{api}/revision/{revision}?blobs=true")
    (args.out / "official_metadata.json").write_text(json.dumps(official, indent=2) + "\n")
    files = {row["rfilename"]: row for row in official["siblings"]}
    config = json.loads((args.model / "config.json").read_text())
    assert config["num_hidden_layers"] == 48 and config["hidden_size"] == 5120
    assert config["num_key_value_heads"] == 8 and "quantization_config" not in config
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    tensors, tensor_bytes = {}, 0
    shard_names = sorted(set(index["weight_map"].values()))
    assert len(shard_names) == 8
    for name in shard_names:
        path = args.model / name
        with path.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            assert 0 < header_size < 16 * 1024 * 1024
            header = json.loads(stream.read(header_size))
        cursor = 0
        rows = sorted(((key, row) for key, row in header.items() if key != "__metadata__"),
                      key=lambda item: item[1]["data_offsets"][0])
        for key, row in rows:
            assert key not in tensors and index["weight_map"][key] == name
            begin, end = row["data_offsets"]
            assert begin == cursor and end - begin == math.prod(row["shape"]) * 2
            assert row["dtype"] == "BF16"
            cursor = end
            tensor_bytes += end - begin
            tensors[key] = row
        assert path.stat().st_size == 8 + header_size + cursor, ("truncated shard", name)
    assert set(tensors) == set(index["weight_map"])
    assert tensor_bytes == index["metadata"]["total_size"]
    assert tensors["model.embed_tokens.weight"]["shape"] == [152064, 5120]
    for layer in range(48):
        assert tensors[f"model.layers.{layer}.self_attn.k_proj.weight"]["shape"] == [1024, 5120]
    required = shard_names + ["config.json", "generation_config.json", "model.safetensors.index.json",
                              "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"]

    def digest(name):
        path = args.model / name
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        meta = files[name]
        assert path.stat().st_size == meta["size"], ("official size mismatch", name)
        if "lfs" in meta:
            assert sha == meta["lfs"]["sha256"], ("official SHA256 mismatch", name)
        else:
            data = path.read_bytes()
            git_sha = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            assert git_sha == meta["blobId"], ("official git blob mismatch", name)
        print(json.dumps({"verified": name, "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
        return {"name": name, "bytes": path.stat().st_size, "sha256": sha,
                "official_identity_matched": True}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        identities = list(pool.map(digest, required))
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    text = "验证本地模型。 Local model verification."
    assert tokenizer.decode(tokenizer.encode(text, add_special_tokens=False).ids) == text
    report = {"passed": True, "model": str(args.model.resolve()), "downloaded": False,
              "official_repository": "Qwen/Qwen2.5-14B-Instruct", "revision": revision,
              "tensor_count": len(tensors), "tensor_bytes": tensor_bytes,
              "dtype": "BF16", "shards": len(shard_names), "files": identities,
              "tokenizer_roundtrip_passed": True, "npu_inference_tested": False,
              "scope": "all required file identities, complete shard layout and tensor dtype/shape checks",
              "elapsed_seconds": time.monotonic() - started}
    (args.out / "model_integrity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
