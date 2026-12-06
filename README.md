# qwen4-35b-a3b-3090-usb

Qwen4-35B-A3B (EXL3, routed experts at 3 bpw MCG) with a **500,480-token context** on one **RTX 3090 24 GB attached to
a Mac mini M4 (16 GB) through a tinygrad Chestnut USB dock**. All 10,240 routed experts, the dense layers, the output
head, the MTP draft layer and a q4_0 KV cache for the whole window are resident on the card; the 41 GB n-gram table is
read from the SSD per token. MTP speculative decoding is on (one draft per verify window). Vision runs on the Mac's GPU.

Since 2026-12-06 the dense projections, the hyper-connection projections and the output head are served as Q8_0
(converted from the 16-bit weights by `pack/q8conv.py`), which is a labelled lossy step: see *Quality* below. The
earlier all-16-bit recipe is commit `6e0c7366c156863f5f9f81739ee68313eb25d7bc` of this repository.

Weights: [`0xSero/Qwen4-35B-A3B-EXL3-MCG3`](https://huggingface.co/0xSero/Qwen4-35B-A3B-EXL3-MCG3) at revision
`893b386483abe42e0e8533c3b0456567daf99c0a`. Engine: [Strata](https://github.com/Niko1221/Strata) at commit
`fb58e0dbc8399662c0e47c76578c6e878b14f6cf` plus the three patches in `patches/strata/`, running on macOS through the
`tgcu` CUDA-runtime shim on tinygrad's NV backend (the rig of
[qwen38-flash-next-3090-usb-offload](https://github.com/sybil-solutions/qwen38-flash-next-3090-usb-offload)).

## Results (2026-12-06)

Best config (`configs/best-config.json.tmpl`), prose, thinking off, unique cold prompts, no output caps, medians.
Harness: `bench/sweep.sh`. Raw cells: `results/runs/2026-12-06-speed-bench-q26/`.

| prefill size | prefill speed | decode speed | concurrency | kv cache | gpu count |
|---|---|---|---|---|---|
| 8k | 1,623 tok/s | 129.3 tok/s | 1 | q4_0, 500,480 tokens | 1 |
| 8k | 1,566 tok/s | 126.5 tok/s per stream (65.3 aggregate) | 2 | q4_0, 500,480 tokens | 1 |
| 8k | 1,594 tok/s | 128.7 tok/s per stream (53.8 aggregate) | 4 | q4_0, 500,480 tokens | 1 |
| 32k | 1,801 tok/s | 124.2 tok/s | 1 | q4_0, 500,480 tokens | 1 |
| 32k | 1,808 tok/s | 125.4 tok/s per stream (29.9 aggregate) | 2 | q4_0, 500,480 tokens | 1 |

The engine runs one sequence at a time, so concurrent requests queue: per-stream decode holds and the aggregate falls.
With no context: decode 134.0 tok/s, time to first token 0.71 s. Greedy, the same essay prompt runs at 145 tok/s
(11.3 ms per verify window, 1.65 tokens per window).

Long context (needle task, temperature 0, `results/runs/2026-12-06-speed-bench-q26-ladder/`): the needle comes back
exactly at every size.

| prompt tokens | prefill speed | time to first token |
|---|---|---|
| 7,820 | 1,218 tok/s | 6.4 s |
| 31,432 | 1,762 tok/s | 17.8 s |
| 127,942 | 1,813 tok/s | 70.6 s |
| 249,974 | 1,732 tok/s | 144.3 s |
| 498,943 | 1,578 tok/s | 316.1 s |

Also checked on this config: reasoning split, a tool round trip, an image read exactly (`results/gates_extra-v26.json`),
and a 4-turn greedy conversation that gives the same four outputs twice (`results/turns-q26.log`).

Against earlier builds (same harness):

| metric | first correct build | 2026-12-05 recipe (`6e0c736`) | 2026-12-06 16-bit best (`q16`) | now |
|---|---|---|---|---|
| decode, 1 user, no context | 49.5 tok/s | 67.6 tok/s | 110.9 tok/s | 134.0 tok/s |
| decode, 1 user, 8k | 49.3 tok/s | 69.1 tok/s | 113.4 tok/s | 129.3 tok/s |
| decode, 1 user, 32k | 47.2 tok/s | 66.6 tok/s | 106.8 tok/s | 124.2 tok/s |
| prefill 8k | 1,057 tok/s | 1,191 tok/s | 1,676 tok/s | 1,623 tok/s |
| prefill 32k | 1,159 tok/s | 1,282 tok/s | 1,857 tok/s | 1,801 tok/s |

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
| `patches/shim/0001-shim-since-fa41f7c.patch` | the tgcu shim's changes since the Flash-Next repository's commit `fa41f7c` |
| `exl3/` | the EXL3 expert library (device modules, host arms, CPU reference); `exl3_strata_a4.cu` + `strata_m4/build_a4.sh` build the kernel-A-at-4-tiles library the best config loads |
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

- One sequence at a time.
- A 499K-token prompt takes 316 s before the first token.
- If the engine is killed mid-transfer the dock's bridge needs a PCIe power cycle and a USB drain before the next
  start (`bench/recover.sh`). Stop the server with SIGTERM.
- The 3090 needs the Chestnut dock and the patched tinygrad NV backend; this is not a stock CUDA setup.
- Where the time goes now (GPU stage profile, `docs/PLAN.md`): ~11.2 ms per verify window of 2 tokens spread over many
  small kernels (experts + shared expert ~2.9 ms, dense GEMVs ~3 ms, hyper-connection reads ~2.6 ms, combine ~1.2 ms,
  head 0.63 ms at ~90% of bandwidth). The remaining levers are kernel work: the EXL3 MoE kernels and launch fusion.
