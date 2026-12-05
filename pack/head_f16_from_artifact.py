#!/usr/bin/env python3
"""Losslessly package the candidate's independent F16 output projection as GGUF."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

ALIGN = 32

def kv_string(key, value):
    b, v = key.encode(), value.encode()
    return struct.pack("<Q", len(b)) + b + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    wmap = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    names = [name for name in wmap if name == "lm_head.weight"]
    assert len(names) == 1, names
    name = names[0]
    with (args.model / wmap[name]).open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        t = hdr[name]
        assert t["dtype"] == "F16" and t["shape"] == [248320, 2048], t
        a, b = t["data_offsets"]
        assert b - a == 248320 * 2048 * 2
        kvs = [
            kv_string("general.architecture", "strata-f16-head"),
            kv_string("general.name", "Qwen4-35B-A3B independent F16 output head"),
            kv_string("strata.head.source", f"{name} @ 849378c8db0d4537b7c6731738147378729d8920"),
            kv_string("strata.head.source_storage_dtype", "F16"),
            kv_string("strata.head.conversion", "none; byte-exact tensor payload"),
        ]
        head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
        head += struct.pack("<Q", len("output.weight")) + b"output.weight"
        head += struct.pack("<I", 2) + struct.pack("<QQ", 2048, 248320)
        head += struct.pack("<I", 1) + struct.pack("<Q", 0)  # GGML_TYPE_F16
        head += b"\0" * ((-len(head)) % ALIGN)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".part")
        sha, left = hashlib.sha256(), b - a
        with tmp.open("wb") as out:
            out.write(head)
            f.seek(base + a)
            while left:
                raw = f.read(min(64 << 20, left))
                assert raw, "truncated source head"
                sha.update(raw)
                out.write(raw)
                left -= len(raw)
        assert tmp.stat().st_size == len(head) + b - a
    receipt = {
        "kind": "candidate_independent_f16_head", "tensor": name, "shape": t["shape"],
        "source_storage_dtype": "F16", "packed_dtype": "F16", "bytes": b - a,
        "roundtrip_error": 0.0, "transform": "byte-exact copy",
        "raw_content_sha256": sha.hexdigest(), "gguf_file": str(args.out),
        "source_tree_sha256": "0fe5924b87a84b4cdb43b4ebea694d04b6da9fb0ea41da4db1d875e19c858995",
    }
    tmp.replace(args.out)
    args.out.with_name(args.out.name + ".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)

if __name__ == "__main__":
    main()
