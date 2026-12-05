#!/usr/bin/env python3
"""Build the Strata MTP runtime from the exact artifact, with no Q8/Q2 step.

Routed experts are copied from the lossless MCG K3 pack. Dense non-expert
matrices stay 16-bit BF16 (FP16 inputs are converted, with error receipts);
1-D Gemma RMSNorm weights become exact FP32 and receive the runtime's +1.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from pack_exl3_artifact import Shards


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def f32_values(raw, dtype):
    if dtype == "F16":
        return raw.view(np.float16).astype(np.float32), "f16"
    if dtype == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32), "bf16"
    if dtype == "F32":
        return raw.view(np.float32), "f32"
    raise ValueError(f"unsupported non-expert dtype {dtype}")


def bf16_round(values):
    values = np.asarray(values, dtype=np.float32)
    assert np.isfinite(values).all(), "non-finite non-expert weight"
    u = values.view(np.uint32).astype(np.uint64)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return (rounded >> 16).astype("<u2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path, help="directory containing mtp_exl3/experts.bin")
    ap.add_argument("--out", required=True, type=Path, help="MTP rt output directory")
    args = ap.parse_args()
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    shards = Shards(args.model, index["weight_map"])
    expert_src = args.root / "mtp_exl3" / "experts.bin"
    expert_meta = json.loads((args.root / "mtp_exl3" / "meta.json").read_text())
    assert sha256_file(expert_src) == expert_meta["sha256"]
    args.out.mkdir(parents=True, exist_ok=True)
    expert_dst = args.out / "experts.bin"
    expert_dst.write_bytes(expert_src.read_bytes())
    assert sha256_file(expert_dst) == expert_meta["sha256"]

    names = sorted(name for name in index["weight_map"]
                   if name.startswith("mtp.") and ".mlp.experts." not in name)
    assert names, "no non-expert MTP tensors"
    lines, records = [], []
    offset = 0
    with (args.out / "dense.bin.tmp").open("wb") as out:
        for name in names:
            raw_u8, info = shards.raw(name)
            shape = info["shape"]
            raw = np.frombuffer(raw_u8, dtype=np.uint8)
            values, source_runtime = f32_values(raw, info["dtype"])
            values = values.reshape(shape)
            short = name[len("mtp."):]
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            pad = (-offset) % 256
            out.write(b"\0" * pad)
            offset += pad
            if len(shape) == 1:
                # mtp_rt.py's exact FP32/GemmaRMSNorm path.
                stored = (values + 1.0).astype("<f4")
                kind, rows, cols = "f32", 1, values.size
                error = 0.0
            else:
                kept = bf16_round(values)
                stored = kept
                kind = "bf16"
                rows, cols = shape[0], int(np.prod(shape[1:]))
                error = float(np.max(np.abs((kept.astype(np.uint32) << 16).view(np.float32) - values))) if values.size else 0.0
            out.write(stored.tobytes())
            nbytes = stored.nbytes
            lines.append(f"{short} {kind} {rows} {cols} {offset} {nbytes}")
            records.append({
                "name": name, "short_name": short, "shape": shape,
                "source_storage_dtype": info["dtype"], "decoded_runtime_dtype": source_runtime,
                "packed_dtype": kind, "bytes": nbytes, "max_abs_error": error,
                "raw_content_sha256": hashlib.sha256(raw_u8).hexdigest(),
            })
            offset += nbytes
    os.replace(args.out / "dense.bin.tmp", args.out / "dense.bin")
    (args.out / "dense.txt").write_text("\n".join(lines) + "\n")
    report = {
        "kind": "exact_mtp_runtime_pack", "valid": True,
        "expert_format": "exl3-k3-mcg-v1", "expert_bytes": expert_dst.stat().st_size,
        "expert_sha256": expert_meta["sha256"], "experts_per_layer": 256,
        "nonexpert_tensors": len(records), "nonexpert_q8_or_q2_used": False,
        "nonexpert_storage_policy": "BF16 for all matrices; exact FP32 for 1-D Gemma RMSNorm +1",
        "dense_bytes": offset, "source_artifact_tree_sha256": expert_meta["source_artifact_tree_sha256"],
        "experts_sha256": sha256_file(expert_dst), "dense_sha256": sha256_file(args.out / "dense.bin"),
        "tensors": records,
    }
    (args.out / "pack-receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "tensors"}, indent=2))


if __name__ == "__main__":
    main()
