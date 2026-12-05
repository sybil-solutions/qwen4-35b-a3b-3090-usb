#!/usr/bin/env python3
"""Write the candidate's token embedding as a one-tensor BF16 GGUF."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

GGUF_TYPE_STRING = 8
GGML_TYPE_BF16 = 30
ALIGN = 32
CHUNK = 64 << 20


def header(path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def kv_string(key, value):
    b = key.encode()
    return struct.pack("<Q", len(b)) + b + struct.pack("<I", GGUF_TYPE_STRING) + struct.pack("<Q", len(value.encode())) + value.encode()


def bf16_round(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("non-finite source embedding")
    u = values.view(np.uint32).astype(np.uint64)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return (rounded >> 16).astype("<u2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    wmap = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    names = [name for name in wmap if name.endswith("embed_tokens.weight") and "visual" not in name and "mtp" not in name]
    assert len(names) == 1, names
    name = names[0]
    hdr, base = header(args.model / wmap[name])
    t = hdr[name]
    assert t["dtype"] in ("F16", "BF16") and len(t["shape"]) == 2, t
    vocab, dim = t["shape"]
    count = vocab * dim
    a, b = t["data_offsets"]
    assert b - a == count * 2
    raw_dtype = t["dtype"]
    print(f"{name}: {vocab} x {dim} {raw_dtype} -> BF16", flush=True)
    kvs = [
        kv_string("general.architecture", "strata-embd"),
        kv_string("general.name", "Qwen4-35B-A3B exact token embedding, BF16"),
        kv_string("strata.embd.source", f"{name} @ 849378c8db0d4537b7c6731738147378729d8920"),
        kv_string("strata.embd.source_storage_dtype", raw_dtype),
    ]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
    head += struct.pack("<Q", len("token_embd.weight")) + b"token_embd.weight"
    head += struct.pack("<I", 2) + struct.pack("<QQ", dim, vocab)
    head += struct.pack("<I", GGML_TYPE_BF16) + struct.pack("<Q", 0)
    head += b"\0" * ((-len(head)) % ALIGN)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".part")
    max_err, raw_hash, written = 0.0, hashlib.sha256(), 0
    with tmp.open("wb") as out, (args.model / wmap[name]).open("rb") as src:
        out.write(head)
        src.seek(base + a)
        left = count * 2
        while left:
            nbytes = min(CHUNK, left)
            raw = src.read(nbytes)
            if not raw:
                raise ValueError("truncated source embedding")
            u16 = np.frombuffer(raw, dtype="<u2")
            values = u16.astype(np.float32) if raw_dtype == "F16" else (u16.astype(np.uint32) << 16).view(np.float32)
            converted = bf16_round(values)
            if raw_dtype == "BF16":
                assert converted.tobytes() == raw
            roundtrip = (converted.astype(np.uint32) << 16).view(np.float32)
            max_err = max(max_err, float(np.max(np.abs(roundtrip - values))))
            raw_hash.update(raw)
            out.write(converted.tobytes())
            left -= len(raw)
            written += len(raw)
    assert written == count * 2
    assert tmp.stat().st_size == len(head) + count * 2
    tmp.replace(args.out)
    report = {
        "kind": "candidate_token_embedding_bf16", "tensor": name, "shape": [vocab, dim],
        "source_storage_dtype": raw_dtype, "packed_dtype": "BF16", "bytes": written,
        "max_abs_roundtrip_error": max_err, "raw_content_sha256": raw_hash.hexdigest(),
        "gguf_file": str(args.out),
    }
    args.out.with_name(args.out.name + ".receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
