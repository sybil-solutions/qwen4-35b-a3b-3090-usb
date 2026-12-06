# Copy of the MCG3 build (16-bit non-experts) with the Strata-native dense projections + LM head rounded through
# Q8_0 (ggml reference: d = amax/127 per 32 along the input dim, q = roundf(w/d), w' = q * fp16(d)). Text layers only.
import json, os, re, sys, torch
from safetensors import safe_open
from safetensors.torch import save_file
SRC, DST = "/src", "/dst"
PAT = re.compile(r"^model\.language_model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
                 r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.shared_expert\.(gate|up|down)_proj|(attn|mlp)_hyper_connection\.input_mix_weight_(down|up))\.weight$|^lm_head\.weight$|^model\.language_model\.hyper_connection_mixer\.input_mix_weight_(down|up)\.weight$")
def q8(w):
    o, i = w.shape
    b = w.float().reshape(o, i // 32, 32)
    d = b.abs().amax(-1, keepdim=True) / 127.0
    idv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
    v = b * idv
    q = torch.trunc(v + torch.copysign(torch.full_like(v, 0.5), v))
    return (q * d.half().float()).reshape(o, i).to(w.dtype)
idx = json.load(open(f"{SRC}/model.safetensors.index.json"))["weight_map"]
shards = sorted({f for k, f in idx.items() if PAT.search(k)})
open("/dst/.shards","w").write("\n".join(shards))
n = 0; err = []
for s in shards:
    out = {}
    with safe_open(f"{SRC}/{s}", "pt") as fh:
        meta = fh.metadata()
        for k in fh.keys():
            t = fh.get_tensor(k)
            if PAT.search(k):
                assert t.dtype in (torch.float16, torch.bfloat16) and t.dim() == 2 and t.shape[1] % 32 == 0, (k, t.dtype, t.shape)
                r = q8(t); err.append(((r.float() - t.float()).norm() / t.float().norm()).item()); t = r; n += 1
            out[k] = t
    os.path.exists(f"{DST}/{s}") and os.unlink(f"{DST}/{s}"); save_file(out, f"{DST}/{s}", metadata=meta)
    print(s, flush=True)
print("rounded", n, "matrices; rel err mean %.5f max %.5f" % (sum(err) / len(err), max(err)))
