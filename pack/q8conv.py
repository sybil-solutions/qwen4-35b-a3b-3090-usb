#!/usr/bin/env python3
"""q8conv.py IN.gguf OUT.gguf [--all-2d]: rewrite a GGUF v3 with selected F16 matrices as Q8_0 (ggml reference rounding).

Header KV bytes are copied verbatim; only the tensor table and data change. Selection (default): the dense projections
read once per decode window (GDN qkv/gate/out, QSA q/k/v/o, indexer q/k, shared expert, LM head). Hyper-connection,
PLE, router, SSM alpha/beta, norms and embeddings stay as they are.
"""
import re, struct, sys, pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path.home() / "q4speed/src/tools"))
from gguf_reader import GGUFFile, BLOCK_GEOMETRY  # noqa: E402

Q8 = re.compile(r"(attn_qkv|attn_gate|ssm_out|attn_q|attn_k|attn_v|attn_output|ffn_(gate|up|down)_shexp|"
                r"indexer\.(q|k)_proj)\.weight$|^output\.weight$")
if __import__("os").environ.get("Q8HC") == "1":   # + the hyper-connection down/up projections (STRATA_HC_Q8)
    Q8 = re.compile(Q8.pattern + r"|hc_(attn|ffn)_(down|up)\.weight$|^output_hc_(down|up)\.weight$")
F16, Q8_0 = 1, 8


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref: d = amax/127, q = roundf(x/d), d stored as fp16."""
    b = x.astype(np.float32).reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    idv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * idv[:, None]
    q = np.trunc(v + np.copysign(np.float32(0.5), v)).astype(np.int8)  # roundf: half away from zero
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def main():
    src, dst = sys.argv[1], sys.argv[2]
    g = GGUFFile(src)
    raw = open(src, "rb")
    # the KV block: re-parse the header to find where the tensor table starts
    raw.seek(0)
    magic, ver, n_t, n_kv = struct.unpack("<IIQQ", raw.read(24))
    for _ in range(n_kv):
        g._str(raw); g._value(raw)
    kv_end = raw.tell()
    raw.seek(0); head = bytearray(raw.read(kv_end))
    align = g.alignment
    plan, off = [], 0
    for t in g.tensors:
        conv = t.type_id == F16 and len(t.shape) == 2 and t.shape[0] % 32 == 0 and bool(Q8.search(t.name))
        ty = Q8_0 if conv else t.type_id
        be, bb = BLOCK_GEOMETRY[{1: "F16", 8: "Q8_0"}.get(ty, t.type_name)]
        nbytes = t.elements // be * bb
        plan.append((t, ty, off, nbytes, conv))
        off = (off + nbytes + align - 1) // align * align
    table = bytearray()
    for t, ty, o, _, _ in plan:
        nb = t.name.encode()
        table += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t.shape))
        table += struct.pack(f"<{len(t.shape)}Q", *t.shape) + struct.pack("<IQ", ty, o)
    with open(dst, "wb") as w:
        w.write(head); w.write(table)
        pos = w.tell(); w.write(b"\0" * ((pos + align - 1) // align * align - pos))
        base = w.tell()
        done_q, done_b = 0, 0
        for t, ty, o, nbytes, conv in plan:
            w.seek(base + o)
            exp = t.expected_bytes()
            raw.seek(g.data_start + t.offset)
            data = raw.read(exp)
            if conv:
                data = q8_0(np.frombuffer(data, dtype=np.float16))
                done_q += 1; done_b += len(data)
            assert len(data) == nbytes, (t.name, len(data), nbytes)
            w.write(data)
        w.truncate(base + off)
    print(f"{dst}: {done_q} matrices to Q8_0 ({done_b / 2**30:.2f} GiB), file {(base + off) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
