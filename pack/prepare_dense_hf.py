#!/usr/bin/env python3
"""Create a linked dense-text HF view of the exact EXL3 artifact.

Routed EXL3 tensors and 128 BF16 table shards remain external to GGUF. The view
keeps non-routed 16-bit weights and the three exact I64 n-gram hash vectors.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

KEEP = {
    "generation_config.json", "configuration.json", "chat_template.jinja",
    "tokenizer.json", "tokenizer_config.json", "tiktoken.model", "encoding_qwen4.py",
    "tokenization_qwen4.py", "processing_qwen4.py", "processor_config.json",
    "preprocessor_config.json", "video_preprocessor_config.json", "qwen4_detector.py",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest["kind"] == "complete_artifact_file_manifest"
    for entry in manifest["files"]:
        path = args.model / entry["path"]
        assert path.is_file() and path.stat().st_size == entry["bytes"], f"missing/incomplete {path}"
    args.out.mkdir(parents=True, exist_ok=True)
    assert not any(args.out.iterdir()), f"refusing to reuse nonempty output {args.out}"

    index_path = args.model / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    config = json.loads((args.model / "config.json").read_text())
    assert config["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    config.pop("quantization_config", None)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    weight_map = {}
    used_shards = set()
    for name, shard in index["weight_map"].items():
        if ".mlp.experts." in name or ".ngram_embedding.shard_" in name:
            continue
        weight_map[name] = shard
        used_shards.add(shard)
    assert weight_map
    assert any(name.endswith("ple_embedding.layer_multipliers") for name in weight_map)
    table_path = args.model / "ngram_embedding.safetensors"
    with table_path.open("rb") as table_file:
        hlen = struct.unpack("<Q", table_file.read(8))[0]
        table_header = json.loads(table_file.read(hlen))
    table_names = sorted(name for name in table_header if name != "__metadata__")
    assert len(table_names) == 128
    for name in table_names:
        index["weight_map"][name] = table_path.name
    used_shards.add(table_path.name)

    # Keep the physical shard index complete. Qwen4MoeTextModel filters the
    # already-indexed lazy tensor dictionary after this consistency check.
    (args.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    for name in sorted(KEEP | used_shards):
        source = args.model / name
        assert source.is_file(), f"required dense input file missing: {source}"
        (args.out / name).symlink_to(source)
    report = {
        "kind": "linked_dense_hf_view", "model": str(args.model), "out": str(args.out),
        "source_artifact_tree_sha256": manifest["artifact_tree_sha256"],
        "dense_weight_tensors": len(weight_map), "linked_shards": sorted(used_shards),
        "excluded_routed_exl3": True, "excluded_bf16_table_shards": True,
        "quantization_config_removed_for_gguf_writer_only": True,
        "index_sha256": hashlib.sha256((args.out / "model.safetensors.index.json").read_bytes()).hexdigest(),
    }
    (args.out / "dense-view.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
