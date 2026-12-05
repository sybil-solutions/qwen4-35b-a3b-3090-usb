# qwen4-35b-a3b-3090-usb

Qwen4-35B-A3B (EXL3, routed experts at 3 bpw MCG, everything else 16-bit) with a **500,480-token context** on one
**RTX 3090 24 GB attached to a Mac mini M4 (16 GB) through a tinygrad Chestnut USB dock**. All 10,240 routed experts,
the dense layers, the output head, the MTP draft layer and a q4_0 KV cache for the whole window are resident on the
card; the 41 GB n-gram table is read from the SSD per token. MTP speculative decoding is on (one draft per verify window).
Vision runs on the Mac's GPU.

Weights: [`0xSero/Qwen4-35B-A3B-EXL3-MCG3`](https://huggingface.co/0xSero/Qwen4-35B-A3B-EXL3-MCG3) at revision
`893b386483abe42e0e8533c3b0456567daf99c0a`. Engine: [Strata](https://github.com/Niko1221/Strata) at commit
`fb58e0dbc8399662c0e47c76578c6e878b14f6cf` plus the two patches in `patches/strata/`, running on macOS through the
`tgcu` CUDA-runtime shim on tinygrad's NV backend (the rig of
[qwen38-flash-next-3090-usb-offload](https://github.com/sybil-solutions/qwen38-flash-next-3090-usb-offload)).

## Results (2026-12-05)

Best config (`configs/best-config.json.tmpl`), prose, thinking off, unique cold prompts, no output caps, medians.
Harness: `bench/sweep.sh`. Raw cells: `results/runs/2026-12-05-speed-bench-best2/`.

| prefill size | prefill speed | decode speed | concurrency | kv cache | gpu count |
|---|---|---|---|---|---|
| 8k | 1,191 tok/s | 69.1 tok/s | 1 | q4_0, 500,480 tokens | 1 |
| 8k | 1,157 tok/s | 67.4 tok/s per stream (40.1 aggregate) | 2 | q4_0, 500,480 tokens | 1 |
| 8k | 1,142 tok/s | 67.6 tok/s per stream (35.8 aggregate) | 4 | q4_0, 500,480 tokens | 1 |
| 32k | 1,282 tok/s | 66.6 tok/s | 1 | q4_0, 500,480 tokens | 1 |
| 32k | 1,286 tok/s | 65.3 tok/s per stream (22.0 aggregate) | 2 | q4_0, 500,480 tokens | 1 |

The engine runs one sequence at a time, so concurrent requests queue: per-stream decode holds and the aggregate falls.
With no context: decode 67.6 tok/s, time to first token 0.71 s.

Long context (needle task, temperature 0, `results/runs/2026-12-05-speed-bench-best2-ladder/`): the needle comes back
exactly at every size.

| prompt tokens | prefill speed | time to first token |
|---|---|---|
| 7,820 | 954 tok/s | 8.2 s |
| 31,432 | 1,268 tok/s | 24.8 s |
| 127,942 | 1,666 tok/s | 76.8 s |
| 249,974 | 1,678 tok/s | 149.0 s |
| 498,943 | 1,575 tok/s | 316.8 s |

Against the first build that produced correct output (same harness, `results/runs/2026-12-05-speed-bench-q4-v1b-baseline/`):

| metric | first correct build | best config |
|---|---|---|
| decode, 1 user, no context | 49.5 tok/s | 67.6 tok/s |
| decode, 1 user, 8k | 49.3 tok/s | 69.1 tok/s |
| decode, 1 user, 32k | 47.2 tok/s | 66.6 tok/s |
| prefill 8k | 1,057 tok/s | 1,191 tok/s |
| prefill 32k | 1,159 tok/s | 1,282 tok/s |

Quality of the weights against the BF16 model (measured by the conversion campaign, not here): mean KL 0.0229 nats on
a 25 x 2,048 panel, top-1 agreement 95.3%. This repository checks correctness of the engine only: needles, a counting
run, reasoning, a tool round trip and an image.

## What is here

| path | content |
|---|---|
| `patches/strata/0001-exl3-tgcu-q4lite-port.patch` | Strata `fb58e0d` to the macOS / tgcu / EXL3 engine with the Qwen4-35B-A3B port |
| `patches/strata/0002-qwen4-35b-a3b-fixes-and-speed.patch` | four correctness fixes and two speed changes on top (below) |
| `patches/shim/0001-shim-since-fa41f7c.patch` | the tgcu shim's changes since the Flash-Next repository's commit `fa41f7c` |
| `exl3/` | the EXL3 expert library (device modules, host arms, CPU reference) |
| `pack/` | the scripts that turn the Hugging Face files into the engine's runtime pack, with their receipts |
| `build/` | the ninja files and build script used on the mini (device fatbins in Docker, host objects with clang) |
| `configs/` | every config of the climb as a template; `render.sh` fills the paths |
| `bench/` | the harness: cells, ladder, A/B chain, standard table, gates |
| `docs/PLAN.md`, `docs/THEORY.md` | the experiment log with every accept and reject, and the ceilings |
| `results/` | the ledger and the raw cells of every run |

### Patch 0002

Correctness. The port still carried four constants of Qwen3.8-Flash-Next:

1. n-gram table: 2,048-wide embeddings and this checkpoint's hash moduli and offsets.
2. Prompt path: the non-expert Linears are exact F16 matrices here, so the batched path multiplies them directly.
3. Prompt path: 8 routed experts per token, not 10 (this one faulted the GPU).
4. Prompt path with rotated q4 KV: 16 query heads, not 24 (this one gave wrong answers past ~3.5K prompt tokens).

Speed:

5. A rows kernel for F16 matrix-vector products (four output rows per block, weights read once for all window tokens):
   decode 51.2 to 61.5-62.1 tok/s. `STRATA_F16_ROWS=0` restores the old kernel.
6. The MoE router: the fast top-k kernel on CUDA (bitwise the generic one) and one routing launch pair per verify
   window instead of one per token: 61.4 to 63.5-65.5 tok/s. `STRATA_ROUTER_FAST=0`, `STRATA_ROUTE_WINDOW=0` restore.

Config (`--spec 8 --mtp-max-t 2 --spec-min-p 0`):

7. A verify window cap of 8 tokens reads prompts 9% faster than a cap of 6 (8k 1,028 to 1,121 tok/s, 32k 1,165 to
   1,287). The cause was not found; the difference is ~150 ms per 2,048-token chunk.
8. One MTP draft per window with no threshold test, instead of up to five drafts that each wait for a threshold over
   USB: decode 67.9-69.3 tok/s against 62.8-64.7 at no context, 66.4-70.9 against 62.0-62.3 at 8k, 65.0-66.8 against
   60.9-63.7 at 32k (three candidate runs, four controls around them).

Rejected, with numbers, in `docs/PLAN.md`: draft thresholds 0.3 and 0.65, two and three unthresholded drafts,
`--prefill 3072`.

Measured but not promoted (`docs/PLAN.md` rows 17-20): the draft layer reads every prompt token inside its attention
window (`--mtp-window`, default 32,768) in small groups after each chunk, which is why prefill is ~1,280 tok/s at 32k
and ~1,670 at 128K and above. `--mtp-window 4096` gave prefill 1,231 tok/s at 8k and 1,749 at 32k with decode unchanged
in one A/B; it was not put through the long-context ladder, the checks or the registry lab, so the best config above
does not use it.

## Run it

`docs/reproduce.md` has the steps and says which of them were run from this repository and which were not.

## Limits

- One sequence at a time.
- A 499K-token prompt takes 317 s before the first token.
- 1.05 GiB of VRAM is free with everything loaded; a larger prompt chunk does not fit next to 500K of KV.
- If the engine is killed mid-transfer the dock's bridge needs a PCIe power cycle and a USB drain before the next
  start (`bench/recover.sh`). Stop the server with SIGTERM.
- The 3090 needs the Chestnut dock and the patched tinygrad NV backend; this is not a stock CUDA setup.
