# qwen4-35b-a3b-3090-usb

Qwen4-35B-A3B (EXL3, routed experts at 3 bpw MCG) with a **500,480-token solo context** (and up to **4 concurrent sequences** with `--batch 4`) on one **RTX 3090 24 GB attached to a Mac mini M4 (16 GB) through a tinygrad Chestnut USB dock**. All 10,240 routed experts, the dense layers, the output head, the MTP draft layer, 6 resident VRAM conversation checkpoint slots, and a q4_0 KV cache for the whole window are resident on the card; the 41 GB n-gram table is read from the SSD per token (with a 4M-row RAM cache). MTP speculative decoding is on (one draft per verify window). Vision runs on the Mac's GPU.

Since 2026-12-06 the dense projections, the hyper-connection projections and the output head are served as Q8_0 (converted from the 16-bit weights by `pack/q8conv.py`, packed in-place into 16B-aligned Q8_0_RSOA at load time), which is a labelled lossy step: see *Quality* below. The earlier all-16-bit recipe is commit `6e0c7366c156863f5f9f81739ee68313eb25d7bc`, and the 2026-12-06 Q8_0 milestone (134 tok/s, C1-only) is commit `f80588ea112bf26b15ffdb63ca62a81910af1037`.

Weights: [`0xSero/Qwen4-35B-A3B-EXL3-MCG3`](https://huggingface.co/0xSero/Qwen4-35B-A3B-EXL3-MCG3) at revision `893b386483abe42e0e8533c3b0456567daf99c0a`. Engine: [Strata](https://github.com/Niko1221/Strata) at commit `fb58e0dbc8399662c0e47c76578c6e878b14f6cf` plus the four patches in `patches/strata/`, running on macOS through the `tgcu` CUDA-runtime shim on tinygrad's NV backend (the rig of [qwen38-flash-next-3090-usb-offload](https://github.com/sybil-solutions/qwen38-flash-next-3090-usb-offload)).

## Results (2026-12-10, `v123-vram-ckpt`)

Best config (`configs/best-config.json.tmpl`, `bin-v79`, `libstrata_exl3_v11.dylib`, `--batch 4`), prose, thinking off, unique cold prompts, no output caps, medians. Raw cells: `results/runs/2026-12-10-speed-bench-ab-v123-vram-ckpt/`, `results/runs/2026-12-10-v123-c4-0ctx/`, `results/runs/2026-12-10-v123-ladder-500k/`.

| prefill size | prefill speed | decode speed | concurrency | kv cache | gpu count |
|---|---|---|---|---|---|
| 0 (73 tok) | 856 tok/s (`0.086 s` TTFT) | **166.5 tok/s** (warm `170.7`) | 1 | q4_0, 500,480 tokens | 1 |
| 0 (75 tok) | 791 tok/s (`0.336 s` p50 TTFT) | **81.0 tok/s per stream (302.6 aggregate, 313.6 rows/s)** | 4 | q4_0, 49,152/slot | 1 |
| 8k | **3,708 tok/s** (needle `4,712`) | **166.1 tok/s** | 1 | q4_0, 500,480 tokens | 1 |
| 32k | **4,585 tok/s** | **156.5 tok/s** (up to `164.4`) | 1 | q4_0, 500,480 tokens | 1 |

Continuous batching (`--batch 4`) runs up to 4 concurrent sequences on the GPU (`STRATA_BATCH_SLOTS=1`, `STRATA_BATCH_DCHAIN=1`, `STRATA_BATCH_CTX=49152`), scaling aggregate decode to **302.6–313.6 tok/s** (5.6×–5.8× vs the 2026-12-06 serial C4 aggregate of 53.8 tok/s). Resident VRAM conversation checkpoints (`STRATA_CKPT_VRAM_SLOTS=6`, 6 × 63.1 MiB) cut multi-turn checkpoint latency from 272–305 ms over USB4 to **61–94 ms** (4/4 turns bitwise exact).

Long context (needle task, temperature 0, `results/runs/2026-12-10-v123-ladder-500k/`): the needle comes back **exact at every size (5/5)**:

| prompt tokens | prefill speed | time to first token | decode (needle) |
|---|---|---|---|
| 7,919 | **4,711.7 tok/s** | **1.681 s** | 220.4 tok/s |
| 30,943 | **4,546.2 tok/s** | **6.806 s** | 213.6 tok/s |
| 127,960 | **4,432.7 tok/s** | **28.868 s** | 207.4 tok/s |
| 249,980 | **4,115.4 tok/s** | **60.742 s** | 193.4 tok/s |
| 498,947 | **3,541.7 tok/s** | **140.878 s** (was 316.1 s) | 177.1 tok/s |

Also verified on `v123-vram-ckpt`: reasoning split (`0.23 s`), tool round trip (`0.47 s`), 4-turn greedy determinism (4/4 bitwise exact), and `646 MiB` free VRAM headroom after 499K + C4.

Against earlier builds (same harness):

| metric | first correct build | 2026-12-05 recipe (`6e0c736`) | 2026-12-06 Q8_0 (`f80588e`) | now (`v123-vram-ckpt`) |
|---|---|---|---|---|
| decode, 1 user, no context | 49.5 tok/s | 67.6 tok/s | 134.0 tok/s | **166.5 tok/s** (warm `170.7`) |
| decode, 1 user, 8k | 49.3 tok/s | 69.1 tok/s | 129.3 tok/s | **166.1 tok/s** |
| decode, 1 user, 32k | 47.2 tok/s | 66.6 tok/s | 124.2 tok/s | **156.5 tok/s** |
| decode, 4 users aggregate | — | — | 53.8 tok/s (serial) | **302.6–313.6 tok/s** (5.6×–5.8×) |
| TTFT, no context | — | — | 0.710 s | **0.086 s** (8.3× faster) |
| prefill 8k (`ab.sh` / needle) | 1,057 tok/s | 1,191 tok/s | 1,623 tok/s | **3,708 / 4,712 tok/s** |
| prefill 32k (`ab.sh`) | 1,159 tok/s | 1,282 tok/s | 1,801 tok/s | **4,585 tok/s** (2.55×) |
| prefill 499k needle TTFT | — | — | 316.1 s (1,578 tok/s) | **140.9 s (3,542 tok/s)** |

### Quality

The 16-bit build's weights score mean KL 0.0229 nats against BF16 on a 25 x 2,048 panel (top-1 agreement 95.3%;
measured by the conversion campaign). The Q8_0 step was scored on the same sealed panel with the same harness by
rounding exactly the matrices this config serves as Q8_0 (the dense projections, shared expert, hyper-connection
down/up, output head; 413 matrices) through the ggml Q8_0 reference in a copy of the 16-bit checkpoint
(`results/quality/q8simhc.py`): **mean KL 0.0235, top-1 95.23%, top-5 99.83%, perplexity 2.617 (2.616 before)**,
inside the 16-bit build's 95% interval (0.0188-0.0279). Not covered by that number: the Q8_0 kernel also rounds the
activations to q8_1, which only the mini's engine does, and Strata's prompt path cannot dump per-position logits for
this pack. The needle ladder, the gates and the 4-turn check above ran on the real engine.

### What changed since the 2026-12-05 recipe (`docs/PLAN.md` from row 21)

All A/Bs are control - candidate - control chains of `bench/ab.sh`; bitwise kernel changes were screened by
ms-per-window on a greedy essay, which repeats to 0.01 ms.

| step | decode, 1 user, no context | how |
|---|---|---|
| 2026-12-05 recipe | 67.6 | one MTP draft per window, 8-token cap |
| next verify window launched behind the draft (`STRATA_DCHAIN=2`), drafter catch-up for every accepted token, 32 us RM time slices on the copy and compute groups | ~100 | the host polls a 112-byte result block instead of syncing |
| Q4_0 draft head (`--mtp-q4 head`, acceptance unchanged), `--mtp-window 4096`, batched BF16 draft K/V in the prompt path | ~104 | prefill 8k +17% |
| compile-time-unrolled F16 GEMV (`STRATA_F16_UNR=2`, bitwise), EXL3 kernel A at 4 tiles per warp (`STRATA_EXL3_A4=1`, same sums) | 110.9 | |
| Q8_0 dense projections and head through the native GEMV (`STRATA_NATIVE_OVER16=1`) | ~128 | labelled lossy; KL 0.0228 |
| Q8_0 hyper-connection projections (`STRATA_HC_Q8=1`) | 134.0 | labelled lossy; KL 0.0235 |

Rejected since, with numbers in `docs/PLAN.md`: `--prefill 3072` and `4096` (prefill -17% and -26% even with
every expert resident), packed Q8 (`STRATA_Q8_PACKED`), BF16 rows for the drafter, the head fused with the last
hyper-connection read, a third verify row, longer time slices, several HC-read kernel variants.

## What is here

| path | content |
|---|---|
| `patches/strata/0001-exl3-tgcu-q4lite-port.patch` | Strata `fb58e0d` to the macOS / tgcu / EXL3 engine with the Qwen4-35B-A3B port |
| `patches/strata/0002-qwen4-35b-a3b-fixes-and-speed.patch` | four correctness fixes and two speed changes on top (below) |
| `patches/strata/0003-native-q8-dense-dchain-f16-unroll-draft-kv.patch` | the 2026-12-06 climb: chained verify windows, batched draft K/V, unrolled F16 GEMV, Q8_0 native matrices over 16-bit ones, Q8_0 HC read (11 files) |
| `patches/strata/0004-v27-to-v123-speed-climb.patch` | the 2026-12-06–2026-12-10 speed climb (`v27`–`v123`, 41 files): continuous `--batch 4` with zero-bubble GPU pipelining, 16B-aligned Q8_0_RSOA dense/HC/head GEMV & dp4a kernels, 284 TOPS INT8 Tensor Core prefill GEMMs (`128x128x64` + `64x128x64`) & INT8 HC upmix, 1-wave BF16-TC GDN chunk prep & scan (`STRATA_GDN_CHUNKED=4`), double-buffered cp.async Q4_0 prefill attention + INT8 block scores, async PLE GCD I/O pool + 4M-row cache, and RAII resident VRAM conversation checkpoint pool (`STRATA_CKPT_VRAM_SLOTS=6`) |
| `patches/shim/0001-shim-since-fa41f7c.patch` | the tgcu shim's changes since the Flash-Next repository's commit `fa41f7c` |
| `exl3/` | the EXL3 expert library (device modules, host arms, CPU reference); `strata_m4/build_v11.sh` builds `libstrata_exl3_v11.dylib` (`a8w2` + `b8_m4_pf4` 4 blk/SM decode + zero-sync on-GPU prefill planner `pfv6`) |
| `pack/` | the scripts that turn the Hugging Face files into the engine's runtime pack, with their receipts; `q8conv.py` makes the Q8_0 GGUFs |
| `build/` | the ninja files and build script used on the mini (device fatbins in Docker, host objects with clang) |
| `configs/` | configs of the climb as templates; `render.sh` fills the paths |
| `bench/` | the harness: cells, ladder, A/B chain, greedy screen, standard table, gates |
| `docs/PLAN.md`, `docs/THEORY.md` | the experiment log with every accept and reject, and the ceilings |
| `results/` | the ledger, the raw cells of every run, the quality-simulation scripts and their metrics |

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

Rejected on 2026-12-05, with numbers, in `docs/PLAN.md`: draft thresholds 0.3 and 0.65, two and three unthresholded drafts,
`--prefill 3072`.

Measured on 2026-12-05 (`docs/PLAN.md` rows 17-20): the draft layer reads every prompt token inside its attention
window (`--mtp-window`, default 32,768) in small groups after each chunk. The current best config sets
`--mtp-window 4096` and writes the draft layer's K/V in the batched prompt path (patch 0003), which is where the
prefill gain since then comes from.

## Run it

`docs/reproduce.md` has the steps and says which of them were run from this repository and which were not.

## Limits

- Up to 4 concurrent sequences (`--batch 4`, 49,152 tokens/slot under batching; full 500,480 tokens solo).
- A 499K-token prompt takes 140.9 s before the first token (3,542 tok/s).
- If the engine is killed mid-transfer the dock's bridge needs a PCIe power cycle and a USB drain before the next
  start (`bench/recover.sh`). Stop the server with SIGTERM.
- The 3090 needs the Chestnut dock and the patched tinygrad NV backend; this is not a stock CUDA setup.
- All experiment rows (`#1`–`#177`) including every accept and reject are recorded in `docs/PLAN.md`.
