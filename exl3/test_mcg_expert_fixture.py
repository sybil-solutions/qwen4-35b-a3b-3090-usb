import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.expanduser("~/qwen4-35b-a3b-exl3-acceptance/runtime/exl3-q4lite"))
sys.path.insert(0, os.path.expanduser("~/exl3"))
import exl3_ref as ref
from pack_exl3_artifact import Shards, pack_blob, BLOB

H, I, TOPK, CB = 2048, 512, 8, 1
OFF = [0, 393216, 397312, 398336, 791552, 795648, 796672, 1189888, 1190912]
root = Path(os.path.expanduser("~/qwen4-35b-a3b-exl3-acceptance/model"))
wm = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
shards = Shards(root=root, weight_map=wm)
blob_bytes = pack_blob(shards, "model.language_model.layers.0.mlp.experts.0")
blob_np = np.frombuffer(blob_bytes, dtype=np.uint8)
parts = {
    "gate": (0, 393216, 393216, 4096, 397312, 1024, (128, 32, 48)),
    "up": (398336, 393216, 791552, 4096, 795648, 1024, (128, 32, 48)),
    "down": (796672, 393216, 1189888, 1024, 1190912, 4096, (32, 128, 48)),
}
weights = {}
for name, (toff, tbytes, soff, sbytes, voff, vbytes, shape) in parts.items():
    tr = blob_np[toff:toff + tbytes].view(np.uint16).reshape(shape)
    suh = blob_np[soff:soff + sbytes].view(np.float16).astype(np.float64)
    svh = blob_np[voff:voff + vbytes].view(np.float16).astype(np.float64)
    print("SLICE_VALUES", name, "voff", voff, "vbytes", vbytes, "slice_elems", (voff + vbytes - voff) // 2, flush=True)
    print("PROJECTION_SHAPES", name, "trellis", tr.shape, "suh", suh.shape, "svh", svh.shape, flush=True)
    reconstructed = ref.reconstruct(tr, 3, CB)
    print("RECONSTRUCTED_SHAPE", name, reconstructed.shape, flush=True)
    weights[name] = ref.weight_orig_f64(reconstructed, suh, svh)
    print("WEIGHT_SHAPE", name, weights[name].shape, flush=True)

rng = np.random.default_rng(3090)
x = (rng.standard_normal(H) * 0.02).astype(np.float32)
ids = np.zeros(TOPK, dtype=np.int32)
w = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
res = np.arange(256, dtype=np.int32)
bo = (rng.standard_normal(H) * 0.01).astype(np.float32)
x64 = x.astype(np.float64)
g, u = x64 @ weights["gate"], x64 @ weights["up"]
y_ref = (g / (1.0 + np.exp(-g)) * u) @ weights["down"]
expected = bo.astype(np.float64) + y_ref
with tempfile.TemporaryDirectory(prefix="mcg_q4lite_") as d:
    for name, arr in (("slots", blob_np), ("res", res), ("x", x), ("ids", ids), ("w", w), ("bo", bo)):
        arr.tofile(Path(d) / f"{name}.bin")
    (Path(d) / "meta.txt").write_text(f"256 1 1 {BLOB} 20 " + " ".join(map(str, OFF)) + " 3\n")
    binary = os.path.expanduser("~/qwen4-35b-a3b-exl3-acceptance/runtime/exl3-q4lite/strata_m4/test_exl3s")
    library = os.path.expanduser("~/qwen4-35b-a3b-exl3-acceptance/runtime/exl3-q4lite/strata_m4/libstrata_exl3.dylib")
    p = subprocess.run([binary, library, d], capture_output=True, text=True, timeout=180)
    print(p.stdout, p.stderr)
    if p.returncode:
        raise SystemExit(p.returncode)
    got = np.fromfile(Path(d) / "bo_out0.bin", dtype=np.float32).astype(np.float64)
    rel = float(np.sqrt(np.mean((got - expected) ** 2) / max(np.mean(y_ref ** 2), 1e-30)))
    gu = np.fromfile(Path(d) / "dq_gu.bin", dtype=np.float16).reshape(1024, 2048).astype(np.float64)
    dd = np.fromfile(Path(d) / "dq_d.bin", dtype=np.float16).reshape(2048, 512).astype(np.float64)
    expected_gu = np.empty_like(gu)
    expected_gu[0::2] = weights["gate"].T
    expected_gu[1::2] = weights["up"].T
    rr = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2) / max(np.mean(b ** 2), 1e-30)))
    gu_err, d_err = rr(gu, expected_gu), rr(dd, weights["down"].T)
    o1 = np.fromfile(Path(d) / "bo_out1.bin", dtype=np.float32)
    rep = np.fromfile(Path(d) / "bo_out_rep.bin", dtype=np.float32)
    report = {"kind": "actual_mcg_expert_runtime", "relative_rms_error": rel,
              "dequant_gate_up_rel_rms": gu_err, "dequant_down_rel_rms": d_err,
              "groups_identical": bool(np.array_equal(got, o1)),
              "repeat_identical": bool(np.array_equal(got, rep)),
              "valid": bool(rel < 0.005 and gu_err < 0.001 and d_err < 0.001 and np.array_equal(got, o1) and np.array_equal(got, rep))}
    print(json.dumps(report, indent=2))
    print("timing", p.stdout.strip().splitlines()[-1])
    raise SystemExit(0 if report["valid"] else 1)
