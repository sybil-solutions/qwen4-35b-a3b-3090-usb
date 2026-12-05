# PLAN - Qwen4-35B-A3B EXL3 3 bpw on the Chestnut RTX 3090 (Mac mini), HOM-496

Targets (from the user): run the 3 bpw EXL3 quant on the 3090 behind the Chestnut dock with a ~500K-token KV, sweep and
climb speed, publish the recipe to sybil-solutions/local-ai-registry.
Constraints: no output caps on any request; MTP stays on; GPU power/clocks untouched; one GPU job at a time; the pop-os
campaign's files on the mini are read-only (work lives in ~/q4speed); context must hold 500,480 tokens (KV q4_0).

All times are the mini's clock (PST), 2026-12-05.

## Log
- 23:55 base1/base2: server would not start - PCIe link down (LTSSM 0x00). `pcie_cycle.py` + `usb_drain.py`, then OK.
- 00:07 base3 (the 14:57 binary of the other campaign, sha 82e36e7d): loads, 500,480 ctx, 10,240 experts resident
  (11.40 GiB), 1,049 MiB free; 45.4 tok/s but garbage text, drafts accepted 1 of 38. REJECT (wrong output).
- 00:09 fix 1 (n-gram/PLE): NG_N_EMBD 2560 -> 2048, the PLE hash moduli/offsets of this checkpoint
  (ngram_aux.safetensors), native_ple_postops N. Build sha 07fceab8. Coherent output; thinking on/off OK;
  decode 57-64 tok/s, drafts accepted ~75%. KEEP.
- 00:21 prompts >= ~1K tokens fail: "blk.0.attn_qkv.weight has no native GGUF blocks". fix 2: the batched prompt path
  takes the exact FP16 matrices (Gemm::f16) when a tensor has no native blocks. KEEP.
- 00:25 GPU fault in the batched prompt path (TGCU_SYNC_EACH=1 pinned it to moe_combine4_kernel). fix 3: router /
  combine kernels in prefill/kernels.cu assumed 10 routed experts per token; this model routes 8 (TOPK). KEEP.
- 00:35 v1a: 1K-3.5K prompts right, 6K/8K wrong (needle missed), one 4K prompt ran away for 32K tokens. Decode alone is
  right past 2,048 tokens (counted 1..1100 exactly, 4,393 tokens). fix 4: with rotated q4 KV the batched path
  rotated T*24 query rows (Flash-Next's head count) instead of T*16 and scrambled the indexer queries behind them. KEEP.
- 00:44 v1b (sha 0e1dbe29): needle ladder 1K/4K/6K/8K/16K/32K/64K/128K/250K all exact.
- 00:50-01:05 ladder3 on v1b: needles exact at 63,300 / 127,968 / 249,961 / 498,977 prompt tokens (KV q4_0, window
  500,480); prefill 1,431 / 1,612 / 1,645 / 1,559 tok/s; TTFT at 499K 320 s. Thinking on and off both finish.
- 01:08 BASELINE sweep v1b (runs/2026-12-05-speed-bench-q4-v1b-baseline, medians): 0-ctx prose C1 decode 49.46 tok/s,
  TTFT 0.74 s; 8k C1 prefill 1,057 / decode 49.3; 8k C2 1,058 / 49.3 per stream (32.5 aggregate); 8k C4 1,066 / 48.7
  (28.4 aggregate); 32k C1 1,159 / 47.2; 32k C2 1,163 / 47.7 (16.8 aggregate). One sequence at a time: C2/C4 queue.
- 01:15 PROFILE v1 (STRATA_VERIFY_PROFILE=1, STRATA_DECODE_TIMING=1): 36.1 ms per verify window at 1.70 tokens/window =
  verify 28.1 + draft 7.3 + commit 0.6. GPU stages 23.5 ms: the 16-bit dense projections dominate (every non-expert
  Linear goes through f16_head_mmvf_kernel: one output row per block, the row re-read per window token, two block
  barriers per token). The EXL3 expert compute is ~1.2 ms. Prompt path: 60% of a chunk is host grouping (ids to the
  host, grouping, back over USB, per layer), GEMMs 13%.

## Climb (one change per experiment; A/B = ab.sh: 0-ctx prose C1 x6 medians, 8k C1 x3, 32k C1 x1; controls on both sides)
| # | time | change | candidate | controls | verdict |
|---|---|---|---|---|---|
| 1 | 01:26 | v2: F16 GEMV rows kernel (4 output rows per block, paired loads, all window tokens in one pass; STRATA_F16_ROWS=0 restores) | decode 61.5 / 62.1 (8k 60.5 / 60.7) | v1 51.2 (8k 49.0) | KEEP, +21% decode, prefill unchanged |
| 2 | 01:40 | --spec-min-p 0.5 -> 0.3 | 58.7 | v2 62.1 / 62.2 | REJECT (-6%: each extra draft is a USB round trip) |
| 3 | 01:49 | --spec 4 -> 6 | decode 61.3, prefill 8k 1,121 / 32k 1,288 | v2 62.2 / 60.9, prefill 1,028 / 1,165 | KEEP (prefill +9%, decode in noise); repeated in #7 |
| 4 | 01:58 | --prefill 2048 -> 3072 | decode 25.7, prefill 469 | v2 60.9 | REJECT: the larger prompt buffers push experts out of VRAM |
| 5 | 02:08 | v3: MoE router - fast top-k kernel on CUDA (bitwise the generic one) + the window routed in 2 launches instead of 2 per token (STRATA_ROUTER_FAST=0 / STRATA_ROUTE_WINDOW=0 restore) | 64.8 / 65.5 / 63.5 | v2 61.4 | KEEP, +5% decode |
| 6 | 02:17 | v3 + --spec 6 (repeat of #3) | decode 63.8, prefill 1,120 / 1,287 | v3 65.5 / 63.5, prefill 1,028 / 1,165 | KEEP (prefill +9%; decode 8k/32k -1..-3%, inside noise) |
| 7 | 02:26 | v3 + --spec-min-p 0.65 | 63.8 | v3 63.5 | REJECT (noise) |
| 8 | 02:30 | v3 + --spec-min-p 0 (all drafts in one go) | 0-ctx 66.2, 8k 62.9, 32k 56.9 | v3 63.5 / 63.2 / 60.5 | REJECT (32k -6%, 0-ctx inside noise) |
| 9 | 02:35 | v3 + --spec 8 | decode 63.9, prefill 1,119 / 1,285 | spec 6: 63.1, 1,122 / 1,288 | REJECT (nothing over --spec 6) |
| 10 | 02:39 | v3 + --spec 8 --mtp-max-t 4 | decode 64.3, prefill 1,120 / 1,286 | spec 6 63.1, v3 64.6 | REJECT (noise) |
| 11 | 03:20 | PROFILE v3 + --spec 4 --spec-min-p 0 (STRATA_DECODE_TIMING=1, essay prompt, temperature 0) | 313 windows, avg T 3.99, 1.97 tokens/window, 27.5 ms/window = verify 20.7 + draft 6.0 (2 ms a draft when all are launched at once; 3.4 ms each with the threshold's round trip); verify is nearly flat in T | | finding: fewer drafts with no threshold test should win |
| 12 | 03:24 | v3 + --spec 6 --mtp-max-t 4 --spec-min-p 0 (3 fixed drafts, window cap 6) | decode 66.0 / 62.2 / 60.9 (0 / 8k / 32k), prefill 1,030 / 1,166 | best 63.6, 63.1 / 62.5, 61.9 / 61.8, 60.6, prefill 1,123 / 1,287 | REJECT (prefill -8%) |
| 13 | 03:31 | v3 + --spec 6 --mtp-max-t 3 --spec-min-p 0 (2 fixed drafts, window cap 6) | decode 67.5 / 63.8 / 59.7, prefill 1,028 / 1,166 | same controls | REJECT (prefill -8%). Finding: prefill follows the verify window cap, not --spec or the threshold: cap 8 reads a 2,048-token chunk ~150 ms faster than cap 6 (every cap-8 run 1,118-1,123 / 1,285-1,288, every cap-6 run 1,027-1,030 / 1,164-1,166). With --mtp-max-t unset, --spec 6 means MTP windows of 6 and a cap of 8 (suffix lookups add 2). Cause not found |
| 14 | 03:40 | v3 + --spec 8 --mtp-max-t 3 --spec-min-p 0 (2 fixed drafts, cap 8) | 66.9 / 64.3 / 64.8; repeat 68.2 / 65.9 / 60.8; prefill 1,121 / 1,287 | best 64.7, 64.1, 63.6, 62.8 / 62.2, 62.3, 62.3, 62.3 / 61.9, 63.7, 61.9, 60.9 | better than best at 0 and 8k, 32k split; superseded by #16 |
| 15 | 03:48 | v3 + --spec 8 --mtp-max-t 4 --spec-min-p 0 (3 fixed drafts, cap 8) | 61.8 / 61.7 / 60.3 | best 64.7, 64.1 / 62.2, 62.3 / 61.9, 63.7 | REJECT (-4% at 0 context) |
| 16 | 03:56 | v3 + --spec 8 --mtp-max-t 2 --spec-min-p 0 (1 fixed draft, cap 8) | 68.6 / 67.6 / 66.8; repeats 67.9 / 70.9 / 65.0 and 69.3 / 66.4 / 65.9; prefill 1,118-1,120 / 1,286-1,287 | best 64.1, 63.5, 63.6, 62.8 / 62.3, 62.0, 62.3, 62.3 / 63.7, 62.2, 61.9, 60.9; prefill 1,120-1,123 / 1,287-1,288 | KEEP: decode +8% / +8% / +6% at 0 / 8k / 32k over the control medians, three runs, each beats every control; prefill unchanged |
| 17 | 04:50 | PROFILE of the prompt path at window cap 6 and cap 8 (STRATA_PREFILL_TIMING=1, pfprof.sh, 8k and 32k needle prompts) | the whole difference is the host's "after each chunk (the draft layer)": 2,912 vs 2,294 ms at 8k, 10,267 vs 7,732 ms at 32k | | finding (answers #13): after every prompt chunk the MTP draft layer reads the chunk's tokens itself, in groups of window-cap tokens (256 launches per 2,048-token chunk at cap 8, 342 at cap 6). The batched pass for it (Prefill::draft_kv) declines here because it wants the drafter's four matrices as Q8_0 and this runtime pack has them as BF16. Only the cells inside --mtp-window (default 32,768) are read, which is why prefill is 1,28x tok/s at 32k and 1,67x at 128K and above |
| 18 | 05:00 | best2 + --mtp-window 4096 | decode 70.4 / 66.8 / 66.5, prefill 8k 1,231, 32k 1,749 | best2 68.3, 69.6 / 66.8, 66.3 / 64.8, 65.1, prefill 1,123, 1,119 / 1,287, 1,287 | prefill +10% at 8k, +36% at 32k, decode inside noise. NOT PROMOTED: see below |
| 19 | 05:07 | best2 + --mtp-window 8192 | decode 68.5 / 67.9 / 65.8, prefill 8k 1,121, 32k 1,659 | same controls (one on each side) | prefill 32k +29%, 8k unchanged (the whole 8k prompt is inside the window), decode inside noise. NOT PROMOTED |
| 20 | 05:14 | best2 + --mtp-window 1024 | decode 67.9 / 68.2 / 69.4, prefill 8k 1,385, 32k 1,826 | control before only (68.3, 69.6 / 66.8, 66.3 / 64.8, 65.1) | prefill +24% at 8k, +42% at 32k, decode inside noise; no control after it. NOT PROMOTED |

Plateau of the config levers at 02:44: #7, #9, #10 landed inside noise. best-config.json = v3 + --spec 6 (best1).
After the profile of #11 the draft count was reopened (a new reason: per-draft cost measured). best-config.json since 04:19 =
v3 + --spec 8 --mtp-max-t 2 --spec-min-p 0 (best2): one MTP draft per window, verify window cap 8.

05:16: the climb stopped here. Another session restarted the server for use (configs/pi-serve.json: best2's arguments,
model name qwen4-35B, listening on the tailnet address), which ended chain k8 before its last control. #18-#20 are
therefore measured but not promoted: a smaller draft window was not put through the needle ladder (the draft layer sees
less of a long prompt, which can lower acceptance there without changing any output), the standard table, the extra
checks or the registry lab. best-config.json stays best2, and everything published is best2.

## Final of best1 (superseded by best2 below; best-config = v3 + --spec 6, engine sha256 0058af0f..., 2026-12-05 02:44-03:04)
Stability ladder (needle task, temperature 0, unique cold prompts, KV q4_0, window 500,480): the needle is returned exactly at
7,820 / 31,432 / 127,942 / 249,974 (50%) / 498,943 (100%) prompt tokens; prefill 952 / 1,267 / 1,666 / 1,674 / 1,571 tok/s;
TTFT at 499K 317.7 s.
Standard table (sweep.sh, prose, thinking off, medians, runs/2026-12-05-speed-bench-best1):

| prefill size | prefill speed | decode speed | concurrency | kv cache | gpu count |
|---|---|---|---|---|---|
| 8k | 1,188 tok/s | 66.1 tok/s | 1 | q4_0, 500,480 tokens | 1 |
| 8k | 1,158 tok/s | 61.6 tok/s per stream (38.1 aggregate) | 2 | q4_0, 500,480 tokens | 1 |
| 8k | 1,164 tok/s | 62.3 tok/s per stream (33.8 aggregate) | 4 | q4_0, 500,480 tokens | 1 |
| 32k | 1,283 tok/s | 61.5 tok/s | 1 | q4_0, 500,480 tokens | 1 |
| 32k | 1,286 tok/s | 62.9 tok/s per stream (19.4 aggregate) | 2 | q4_0, 500,480 tokens | 1 |

0-context prose C1: decode 62.5 tok/s, TTFT 0.71 s. The engine runs one sequence at a time, so C2/C4 queue: per-stream
decode stays, aggregate falls.
Extra checks on the same server: reasoning split (answer 130, reasoning_content present), tools round trip (get_weather,
code quoted), vision (the text of a PNG read back; the vision tower runs on the Mac's GPU).

## Final (best2: best-config = v3 + --spec 8 --mtp-max-t 2 --spec-min-p 0, engine sha256 0058af0f..., 2026-12-05 04:19-04:39)
Stability ladder (needle task, temperature 0, unique cold prompts, KV q4_0, window 500,480): the needle is returned exactly at
7,820 / 31,432 / 127,942 / 249,974 (50%) / 498,943 (100%) prompt tokens; prefill 954 / 1,268 / 1,666 / 1,678 / 1,575 tok/s;
TTFT at 499K 316.8 s.
Standard table (sweep.sh, prose, thinking off, medians, runs/2026-12-05-speed-bench-best2):

| prefill size | prefill speed | decode speed | concurrency | kv cache | gpu count |
|---|---|---|---|---|---|
| 8k | 1,191 tok/s | 69.1 tok/s | 1 | q4_0, 500,480 tokens | 1 |
| 8k | 1,157 tok/s | 67.4 tok/s per stream (40.1 aggregate) | 2 | q4_0, 500,480 tokens | 1 |
| 8k | 1,142 tok/s | 67.6 tok/s per stream (35.8 aggregate) | 4 | q4_0, 500,480 tokens | 1 |
| 32k | 1,282 tok/s | 66.6 tok/s | 1 | q4_0, 500,480 tokens | 1 |
| 32k | 1,286 tok/s | 65.3 tok/s per stream (22.0 aggregate) | 2 | q4_0, 500,480 tokens | 1 |

0-context prose C1: decode 67.6 tok/s, TTFT 0.71 s.
Extra checks on the same server (logs/gates_extra-best2.json): reasoning split (answer 130, reasoning_content present),
tools round trip (get_weather, code quoted), vision (the text "KIWI 4821" of a PNG read back exactly).

## STATUS
| metric | baseline (v1b, first correct build) | now | practical ceiling (THEORY.md) | how measured |
|---|---|---|---|---|
| decode C1, 0 context | 49.5 tok/s | 67.6 tok/s (+37%) | ~250 tok/s | sweep.sh, median of 6, prose, thinking off |
| decode C1, 8k | 49.3 tok/s | 69.1 tok/s (+40%) | | median of 3 |
| decode C1, 32k | 47.2 tok/s | 66.6 tok/s (+41%) | | median of 3 |
| prefill 8k | 1,057 tok/s | 1,191 tok/s (+13%) | ~6,200 tok/s | median of 3, cold unique prompts |
| prefill 32k | 1,159 tok/s | 1,282 tok/s (+11%) | | median of 3 |
| context | 500,480 tokens, needle exact at 498,977 | same, needle exact at 498,943 | one 500K sequence fits | ladder |

What gave the gains: the F16 GEMV rows kernel (+21% decode), the router's fast top-k and one routing launch pair per
window (+5% decode), a verify window cap of 8 tokens (+9% prefill), one MTP draft per window with no threshold test
(+6-8% decode).
What limits further gains (profile of v2 with thresholded drafts, 28.4 ms per verify window at 1.71 tokens per window;
with best2 a window is one verify pass of ~20 ms plus one ~2 ms draft):
- the verify pass itself: ~20 ms a window and nearly flat in window size, so tokens per window is what is left to
  raise; a second and third unthresholded draft did not pay (#14, #15), a thresholded one costs a USB round trip;
- the n-gram rows of each window are read from the SSD and uploaded over USB while the card waits at layer 1 (~1.1 ms);
- the hyper-connection reads (~3.5 ms over 40 layers) and the EXL3 expert pre stage (in "shared+quant", 3.2 ms);
- the dense 16-bit matrices and the head are now near their bandwidth floor (dense ~4.5 ms, head 1.2 ms per window).
- prompts: 60% of a chunk is host grouping round trips per layer over USB; a larger chunk does not fit next to 500K of KV.
Remaining levers, by estimated value / cost: (1) drafts chained on the card with the threshold test in the graph (no USB
round trip per draft; part of this was taken by best2's single unthresholded draft), est. +3-6% decode, medium; (2) the prompt path's per-layer grouping on the device, est. +30-50%
prefill, large; (3) fusing the hyper-connection read kernels for the window, est. +5%, medium; (4) trading context for
a 3072/4096 prompt chunk (a smaller KV window frees the VRAM), config only, not tried because 500K was the target.
(5) answered by #17. Next two steps when the card is free, both for prefill inside the draft window (8k-32k prompts):
(a) validate --mtp-window 4096 (ladder to 499K, table, checks, lab) and promote it: config only, 8k +10%, 32k +36%
measured; (b) let Prefill::draft_kv take BF16 draft matrices so the draft layer's K/V are written by the batched prompt
path: est. 8k ~1,400-1,440 tok/s in ab.sh's cell with the default window (w1k's 1,385 still pays for 1,088 cells of the old pass). A
patch for (b) is written but was never built or run (wip/0003-draft-kv-bf16.wip.patch on the mini, not in this
repository's patches).
