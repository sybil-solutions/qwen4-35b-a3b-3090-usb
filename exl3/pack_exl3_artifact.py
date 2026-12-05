#!/usr/bin/env python3
"""Losslessly pack the exact artifact's routed EXL3 experts for Strata/tgcu.

Every blob is gate.trellis/suh/svh | up.trellis/suh/svh | down.trellis/suh/svh.
The MCG scalar is validated and omitted: the runtime codebook is part of the
format marker, not a quantized weight. No values are decoded or re-encoded.
"""
import argparse
import datetime
import hashlib
import json
import os
import struct
from pathlib import Path

BLOB = 1195008
PROJECTION_BYTES = 398336
N_EXPERT = 256
MCG_VALUE = -877912083
EXPECTED = {
    "gate_proj": ([128, 32, 48], [2048], [512]),
    "up_proj": ([128, 32, 48], [2048], [512]),
    "down_proj": ([32, 128, 48], [512], [2048]),
}
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Shards:
    def __init__(self, root, weight_map):
        self.root = root
        self.weight_map = weight_map
        self.cache = {}

    def info(self, name):
        shard = self.weight_map.get(name)
        assert shard is not None, f"missing indexed tensor {name}"
        if shard not in self.cache:
            path = self.root / shard
            with path.open("rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hlen))
            self.cache[shard] = (path, 8 + hlen, header)
        path, base, header = self.cache[shard]
        assert name in header, f"{name} absent from physical shard {shard}"
        info = header[name]
        a, b = info["data_offsets"]
        return path, base + a, b - a, info

    def raw(self, name):
        path, offset, size, info = self.info(name)
        with path.open("rb") as f:
            data = os.pread(f.fileno(), size, offset)
        assert len(data) == size, f"short tensor read {name}"
        return data, info


def pack_blob(shards, prefix):
    parts = []
    for projection in PROJECTIONS:
        expected_trellis, expected_suh, expected_svh = EXPECTED[projection]
        for suffix, expected_shape in zip(("trellis", "suh", "svh"), (expected_trellis, expected_suh, expected_svh)):
            name = f"{prefix}.{projection}.{suffix}"
            data, info = shards.raw(name)
            assert list(info["shape"]) == expected_shape, (name, info["shape"], expected_shape)
            assert info["dtype"] == ("I16" if suffix == "trellis" else "F16"), (name, info["dtype"])
            expected_bytes = 393216 if suffix == "trellis" else (4096 if expected_shape[0] == 2048 else 1024)
            assert len(data) == expected_bytes, (name, len(data), expected_bytes)
            parts.append(data)
        marker_name = f"{prefix}.{projection}.mcg"
        marker, info = shards.raw(marker_name)
        assert info["dtype"] == "I32" and info["shape"] == [] and len(marker) == 4
        assert struct.unpack("<i", marker)[0] == MCG_VALUE, marker_name
    blob = b"".join(parts)
    assert len(blob) == BLOB, (prefix, len(blob), BLOB)
    return blob


def pack_group(shards, model, out_root, kind, source_tree):
    out = out_root / ("pack" if kind == "text" else "mtp_exl3")
    receipts = out / "layers"
    receipts.mkdir(parents=True, exist_ok=True)
    path = out / "experts.bin"
    first, last = (0, 40) if kind == "text" else (0, 1)
    expected_bytes = (last - first) * N_EXPERT * BLOB
    with path.open("ab") as f:
        f.truncate(expected_bytes)
    layer_records = []
    for layer in range(first, last):
        prefix = f"model.language_model.layers.{layer}.mlp.experts" if kind == "text" else "mtp.layers.0.mlp.experts"
        receipt = receipts / f"layer-{layer:02d}.json"
        hashes = []
        layer_hash = hashlib.sha256()
        layer_start = (layer - first) * N_EXPERT * BLOB
        rewrite = True
        if receipt.is_file() and path.stat().st_size == expected_bytes:
            previous = json.loads(receipt.read_text())
            if previous.get("source_artifact_tree_sha256") == source_tree:
                with path.open("rb") as verify_file:
                    layer_hash_data = os.pread(verify_file.fileno(), N_EXPERT * BLOB, layer_start)
                if hashlib.sha256(layer_hash_data).hexdigest() == previous["layer_sha256"]:
                    layer_records.append(previous)
                    rewrite = False
                    print(f"{kind} layer {layer}: verified existing receipt, skip", flush=True)
        if not rewrite:
            continue
        with path.open("r+b") as f:
            for expert in range(N_EXPERT):
                blob = pack_blob(shards, f"{prefix}.{expert}")
                offset = layer_start + expert * BLOB
                written = os.pwrite(f.fileno(), blob, offset)
                assert written == len(blob), (kind, layer, expert, written)
                hashes.append(hashlib.sha256(blob).hexdigest())
                layer_hash.update(blob)
                if (expert + 1) % 32 == 0:
                    print(f"{kind} layer {layer}: {expert + 1}/{N_EXPERT}", flush=True)
            os.fsync(f.fileno())
        record = {
            "kind": kind, "layer": layer, "experts": N_EXPERT, "blob_bytes": BLOB,
            "offset": layer_start, "layer_sha256": layer_hash.hexdigest(),
            "expert_sha256": hashes, "source_artifact_tree_sha256": source_tree,
        }
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1) + "\n")
        tmp.replace(receipt)
        layer_records.append(record)
    final = {
        "format": "exl3-k3-mcg-v1", "kind": kind, "experts_per_layer": N_EXPERT,
        "layers": last - first, "blob_bytes": BLOB, "projection_bytes": PROJECTION_BYTES,
        "bytes": expected_bytes, "sha256": sha256_file(path),
        "source_model": str(model), "source_artifact_tree_sha256": source_tree,
        "layer_sha256": [record["layer_sha256"] for record in layer_records],
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    marker = out / ("exl3_experts.txt" if kind == "text" else "meta.json")
    tmp = marker.with_suffix(".tmp")
    if kind == "text":
        fields = [
            ("gate_trellis", 0, 393216), ("gate_suh", 393216, 4096), ("gate_svh", 397312, 1024),
            ("up_trellis", 398336, 393216), ("up_suh", 791552, 4096), ("up_svh", 795648, 1024),
            ("down_trellis", 796672, 393216), ("down_suh", 1189888, 1024), ("down_svh", 1190912, 4096),
        ]
        lines = [
            "# strata exl3 experts v1: exl3-k3-mcg-v1 "
            f"(n_expert {N_EXPERT}, n_embd 2048, n_ff 512, K 3, cb 1, blob {BLOB})",
        ]
        lines += [f"field {name} {offset} {nbytes}" for name, offset, nbytes in fields]
        assert fields[-1][1] + fields[-1][2] == BLOB
        assert fields[-1][1] == fields[-2][1] + fields[-2][2]
        lines += [
            f"{record['layer']} {record['offset']} {N_EXPERT * BLOB} {record['layer_sha256']}"
            for record in layer_records
        ]
        tmp.write_text("\n".join(lines) + "\n")
        (out / "exl3-pack.json").write_text(json.dumps(final, indent=2) + "\n")
    else:
        tmp.write_text(json.dumps(final, indent=2) + "\n")
    tmp.replace(marker)
    print(json.dumps({k: v for k, v in final.items() if k != "layer_sha256"}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--mtp-only", action="store_true")
    args = ap.parse_args()
    assert not (args.text_only and args.mtp_only)
    source = json.loads(args.manifest.read_text())
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    shards = Shards(args.model, index["weight_map"])
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.mtp_only:
        pack_group(shards, args.model, args.out, "text", source["artifact_tree_sha256"])
    if not args.text_only:
        pack_group(shards, args.model, args.out, "mtp", source["artifact_tree_sha256"])


if __name__ == "__main__":
    main()
