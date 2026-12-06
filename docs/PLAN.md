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

## Climb, part 2 (pop-os session takes over, 2026-12-05 09:10 onward; the MacBook thread is offline)
The user resumed the speed work ("keep speed climbing ... way not even close to its limit"); MTP stays on and maxed.
Quick screens (screen.sh: boot, 3 greedy essay requests via prof.py, thinking off, 836 tokens each; deterministic to
+-0.2 tok/s) pick candidates; winners then go through ab.sh with controls on both sides as before.

| # | time | change | candidate | controls | verdict |
|---|---|---|---|---|---|
| 21 | 09:15 | PROFILE best2 (greedy essay, STRATA_DECODE_TIMING=1, STRATA_VERIFY_PROFILE=1; then a shim call profiler TGCU_CALLPROF=1 + one-window call trace, both added to shim/tgcu_api.py, off by default) | 22.0 ms/window at 1.67 tokens/window (76.2 tok/s greedy) = verify 17.1 + commit 0.85 + draft 4.05. GPU stage stamps sum to 15.4 ms. Call trace of one window: verify graph 14.9 ms of GPU incl. ~1 ms stalled at layer 1 for the n-gram rows; the other ~7.2 ms is serial USB/host: 9 separate 150 us pushes before verify (1.5 ms), 3 submissions (~0.5 ms each), 4 diffed pushes before the draft each preceded by a USB semaphore read (1.5 ms), a 0.95 ms copy-engine pull after the draft sync, 3 queries that each read the semaphore right after submitting (0.4 ms), the 16 KB n-gram push through the copy engine (1.1 ms) | | finding: ~1/3 of every window is USB round trips, ~150 us each; cut their count |
| 22 | 09:35 | TGCU_BAR_MAX 1024 -> 65536 (BAR reads and writes up to 64 KB instead of the copy engine) | 50.9 tok/s, 32.9 ms/window | 76.1 / 76.2 | REJECT (-33%): large BAR reads are very slow; writes and reads get separate limits (TGCU_BAR_WMAX) |
| 23 | 10:05 | shim: TGCU_SEM_CACHE=1 (a push reads the GPU semaphore only when the cached completed value cannot answer) + TGCU_QUERY_LAZY=1 (the first query after a new submission answers not-ready without the USB read); bin-v4 | screen 79.5 tok/s, 21.1 ms/window | v4 control 76.2 / 76.2 (= v3) | KEEP (screen; A/B in the final chain) |
| 24 | 10:05 | TGCU_BAR_WMAX=32768 (writes up to 32 KB as one streaming BAR write instead of the copy engine; reads stay at 1 KB) | +3.2 ms/window (screen on the broken first v4 build, see trap below) | same build's control | REJECT: a 16 KB streaming BAR write is slower than the copy engine (~0.15 ms + ~0.15 ms per KB) |
| 25 | 10:20 | STRATA_TGCU_PACK=1 (engine, bin-v4): the verifier's 9 per-window inputs + argmax row in ONE mapped block (one push instead of nine); the drafter's 7 small buffers in one auto-synced block; TGCU_BAR_WMAX=4096 so a 1.3-1.9 KB block is one BAR write | screen 84.8 tok/s, 19.8 ms/window | 76.2 / 76.2 | KEEP |
| 26 | 10:45 | #25 + #23 | screen 86.2, 19.4 ms/window | #25 84.9 / 84.9 | KEEP |
| 27 | 11:05 | STRATA_TGCU_PACK=2 (bin-v5): the drafter's block managed by hand: inputs pushed as one write before the launch, out + prob (192 B) pulled as one BAR read after the sync - the auto pull of the whole block went through the copy engine (~1 ms) | screen 89.7, 18.7 ms/window | #26 86.2 / 86.3 | KEEP |
| 28 | 11:15 | MEASURE: launch cost of a dependent-QMD graph chain (launchbench.py, graph of 1500 memsets) | 1.0 us per launch (1-block), 1.1 us (83-block); a bare launch + sync round trip 0.83 ms | | finding: the verify graph's 1,452 launches cost ~1.5 ms; its ~13 ms is the kernels themselves |
| 29 | 11:35 | STRATA_PLE_PRE=1 (bin-v6): the n-gram rows + flag 1 as one copy-engine job armed before the verify launch, gated on a sentinel; after the SSD gather only control + bulk OUT | screen 91.35, 18.34 ms/window | #27 89.7 / 89.7 | KEEP |
| 30 | 11:55 | STRATA_SAMPLE_EARLY=1 (bin-v7): when sampling, the verifier's sampler is queued on the GPU before the window's sync instead of after it (one round trip less per window) | sampled (temp 0.7) 18.4 ms/window; greedy 91.3 (unchanged path) | v7 without it 19.5 / 19.5 ms/window sampled | KEEP (+6% sampled; sampled text sha identical) |
| 31 | 12:10 | RETEST draft count on v7-all (--mtp-max-t 3 / 4) now that host overhead is lower | t3 91.2 tok/s (21.6 ms, 1.97 tokens/window), t4 84.7 | t2 91.3 (18.35 ms, 1.67) | REJECT: verify grows ~2.4 ms per extra row (EXL3 routed experts are compute bound), so a second draft still does not pay |
| 32 | 10:39 | A/B (ab.sh panel, chain A7): v7-all (#23 + #25 + #27 + #29 + #30, bin-v7) vs best2 | v7a 85.64 / 85.6 / 83.58, v7b 85.99 / 84.8 / 82.74 tok/s (0 / 8k / 32k C1); prefill 8k 1,125 / 1,128, 32k 1,293 / 1,294 | best2a 70.01 / 68.11 / 64.82, best2b 70.39 / 66.37 / 65.96; prefill 1,122 / 1,287 | ACCEPT (+22% decode at 0 ctx, +27% at 8k and 32k, prefill unchanged); qualify before promotion |
| 33 | 10:58 | shim TGCU_GBATCH=1 (bin-v8 = v7 + #34's code, off by default): a graph that does not spin on a host flag keeps its pushbuffer back and goes out at the front of the next submission (commit + draft in one) | screen 91.35, 18.34 ms/window | v8 control 91.1-91.3, 18.35-18.41 | REJECT (no change; kept in the shim, off) |
| 34 | 11:05 | STRATA_DCHAIN=1 + STRATA_MTP_CATCHUP_ALL=1 (bin-v8): after the verify graph, one kernel on the card computes the accepted count, writes the commit counts and the drafter's inputs; the commit and draft graphs are queued before the window's sync (no host push, one sync and one pull round instead of three); catch-up-all keeps the draft graph's T fixed (the same drafts: the rejected row's cell is never read before it is rewritten). Device and host accepted counts are checked every window | greedy screen 99.0 tok/s, 16.92 ms/window (1.68 tokens/window); sampled (0.7) 16.94 ms vs 18.37; catch-up-all alone (#33 config) 91.3 | v8 control 91.1-91.3 (18.35-18.41 ms) | KEEP (+8.5% greedy, +8% sampled; greedy and seeded sampled text identical to control) |
| 35 | 11:15 | #34 without TGCU_GBATCH | 98.98, 16.93 ms/window | #34 with it 16.92 | GBATCH not needed: candidate v8-dcng = v7-all + DCHAIN + CATCHUP_ALL |
| 36 | 11:25 | STRATA_DCHAIN=2 (bin-v9): the next window's verify inputs staged on the card after the draft (tokens {out[a], draft}, steps, positions, handshake words), its n-gram copy job armed and its graph launched before this window's results are read; the host polls one 112 B result block (BAR) instead of syncing; an unused window at the end of a request is released and finished, the n-gram history restored from a backup taken before it | first build: ERR 'device accepted 1, host 0' after ~27 tokens; the engine then aborted and the bridge dropped (recover.sh brought it back, smoke ok) | | BUG: the completion word was the LAST word of the one BAR read, so a read could see it new and the draft word before it stale. Fix: completion word at the lowest address (read first); drain on that error path |
| 37 | 11:50 | #36 fixed | greedy 99.23 tok/s, 16.82 ms/window; sampled (0.7) 15.95 ms; greedy + seeded sampled shas = control; turns.py (4-turn greedy conversation, each turn on the previous answer) identical to v7-all turn by turn | DCHAIN=1 98.98, 16.93 ms; sampled 16.94 | greedy inside noise. FINDING: window periods are bimodal at exactly 15 and 16 x 1.048 ms (GPU-clock and host traces agree): the pre-armed n-gram copy job's semaphore acquire fails, the copy channel yields and is rescheduled only at the next RM time slice (1,024 us, the shim's TGCU_TS_C default) |
| 38 | 12:05 | TGCU_TS_C (copy-engine channel group's RM time slice; scheduler setting, not power/clock) 1024 -> 100 / 32 us, on #37 | ts100: 107.6 / 107.0; ts32: 110.0 / 110.2 tok/s, 15.17 ms/window (requests 2-3); shas = control | #37 99.23 (16.82 ms) | KEEP ts32 (+11%) |
| 39 | 12:25 | TGCU_TS_C sweep on #37 (requests 2-3, tok/s): 8 -> 107.3, 16 -> 107.7, 24 -> 108.9, 32 -> 110.0 / 110.2 (repeat 110.15 / 109.9), 48 -> 108.9, 64 -> 107.5, 100 -> 107.3; DCHAIN=1 + ts32 -> 95.5 (worse than its 99.0) | | | 32 us kept, for the pipelined path only (DCHAIN=1 loses with it) |
| 40 | 13:10 | STRATA_DCHAIN_EARLYGO=1 (bin-v10, the poll does the next window's n-gram gather + CE go at once) vs v10-ctl (same binary, off): requests 2-3 15.14 / 15.14 ms/window both, 110.3 vs 110.3 tok/s; shas b5d10f93bcfe both, 4-turn TURNS identical | 110.3 | 110.3 | REJECT (noise): with TS_C=32 the CE job is no longer waiting on the go; the code stays in, off by default |
| 41 | 14:05 | A/B (ab.sh, chain c3: best2c, dc2a, v7c, dc2b, best2d): v10-ctl = v7-all + bin-v10 + STRATA_MTP_CATCHUP_ALL=1 + STRATA_DCHAIN=2 + TGCU_TS_C=32 | decode 0/8k/32k 98.5/100.1/93.3 and 100.2/96.7/90.0; prefill 8k/32k 1,122/1,293 and 1,128/1,292 | best2 68.2/68.1/64.7 and 67.1/70.0/67.0 (prefill 1,121/1,287); v7-all 87.4/85.1/82.0 (1,129/1,295) | ACCEPT: +46% over best2, +14% over v7-all at every context, prefill unchanged; qualification next |
| 42 | 15:20 | QUALIFY v10-ctl (final.sh q10 with CFG, runs/2026-12-05-speed-bench-q10{,-ladder}; logs/gates_extra-v10.json; turns) | needles exact at 8K/32K/128K/250K/499K (40129, 54707, 26446, 50062, 12599); sweep C1 decode 0/8k/32k 101.2/97.9/96.3, prefill 8k/32k 1,200/1,288; C2 8k 98.8/stream; reasoning split ok (130), tools round trip ok (KX-48213), vision 'KIWI 4821' exact; 4-turn shas = v7-all; greedy essay sha b5d10f93bcfe | best2 sweep (same harness) | PROMOTED: best-config.json = v10-ctl (old: configs/best2-config.json, pi-serve-best2.json); pi-serve.json regenerated. Note: STRATA_VERIFY_PROFILE errors with DCHAIN=2 (profile with DCHAIN off) |
| 43 | 15:30 | MEASURE: EXL3 decode MoE microbench (exl3-q4lite/strata_m4/bench_exl3dec.cpp, kbench.sh; real layer-20 blobs, graph of 200 pre+post) | 2 rows (16 distinct experts): pre (f2h+plan+rot+A) 49.6 us + B 34.6 = 84 us/layer (227 GB/s of expert bytes); 13 distinct 78.5; 1 row 49.0; 3 rows 97.6. Not graphed: ~134 us/layer flat (host launch floor) | | finding: ~3.2 ms of the window is the routed experts; A is wave-bound (128 blocks of 512 threads, 2 per SM by registers) |
| 44 | 15:35 | EXL3_COOP_REG3: register-form 3 bpw dequant on sm_86 (upstream keeps 3 bpw on the staged path on Ampere) | 2 rows 86.1 / 79.7 us/layer, outputs hash-identical | ctl 84.2 / 78.5 | REJECT (-1..2%), upstream's choice confirmed |
| 45 | 15:45 | EXL3 coop tile width MOE_COOP_WNT (columns per warp; per-column sums unchanged - outputs hash-identical): WNT 1 / 4 vs 2 (microbench, us/layer at 2 rows, 16 / 13 / 8 distinct experts) | WNT 4: kernel A 38.9 / 39.5 / 38.6 (ctl 49.5 / 49.3 / 29.7), kernel B 34.4 / 37.9 / 29.6 (ctl 34.3 / 29.6 / 25.4); WNT 1: everything slower | ctl2 83.8 / 78.6 / 54.8 total | finding: A wants 4 tiles per warp (more independent loads per warp), B wants 2 (WNT 4 = 100 registers, 1 block per SM); next: A at 4 + B at 2 in one library |
| 46 | 15:50 | EXL3 coop prefetch ring PF 4 -> 8 (fold cadence unchanged: same sums) | 2 rows 94.0 / 85.6 us/layer; with WNT 4: 75.5 / 78.0 | 83.7 / 78.0 | REJECT (B slower, A within 2 us) |
| 47 | 16:10 | bin-v11: HC read variants, bitwise (greedy sha b5d10f93bcfe kept): STRATA_GR_FAST=1 (the existing latency-hidden up kernel; its 33rd-chunk tail read past the 256-wide w_up rows - fixed: UP_TAIL only when LR > 256) and STRATA_HC_DOWN4=1 (staged down on 65 blocks of 4 warps instead of 33 of 8) | screen 15.14 (up) / 15.20 (down) / 15.15 (both) ms/window; GPU profile (DCHAIN 0): hc0 down 0.40+0.13 vs 0.33+0.11, hc0 up 0.39+0.13 vs 0.42+0.14, hc-read1 1.39+0.47 vs 1.34+0.45 | ctl 15.14 / 15.14 | REJECT both (inside noise or worse; the down projection is not starved of SMs). Kept in the source, off by default |
| 48 | 16:20 | TGCU_TS_G (compute group's RM time slice, default 1,024 us) on v11-both: 64 / 256 | 14.93-14.97 / 15.02-15.06 ms/window (111.8 / 111.2 tok/s); sha unchanged | v11-both 15.15 (110.25) | promising: sweep on the best stack next |
| 49 | 16:45 | TGCU_TS_G sweep on v11-ctl (= best on bin-v11): 16 / 32 / 64 / 128 | 14.80-14.82 / 14.79-14.83 / 14.82-14.83 / 14.82-14.87 ms/window; 112.6-112.9 tok/s; shas b5d10f93bcfe | ctl 15.13-15.14 (110.3) before and after | KEEP 32 (+2.2%): any slice <= 128 us does it; the 1,024 us default slice delayed the compute group behind the copy engine's jobs |
| 50 | 16:55 | EXL3 A4: one library with kernel A at 4 tiles per warp (namespace exl3_moe_coop_w4) + B at 2 (STRATA_EXL3_GPU_LIB=libstrata_exl3_a4.dylib, STRATA_EXL3_A4=1); microbench hash-identical at 1/2/3 rows, 2 rows 76.3 / 73.6 / 67.9 us (ctl 84.1 / 77.9 / 54.6) | screen 14.73-14.77 ms/window, 113.0-113.3 tok/s; sha kept | v11-g32 14.79-14.86 (112.4-112.9) both sides | marginal (+0.5%), NOT PROMOTED: a second kernel module for 0.07 ms; the shared expert's forked stream already fills kernel A's tail |
| 51 | 17:05 | DIAG STRATA_DIAG_NOPLEWAIT=1 (bin-v12; wrong output, timing only): the next window's layer-1 wait for the n-gram rows preset to pass | 14.75-14.79 ms/window (1.60 tokens/window: the stale rows change the drafts) | ctl 14.79-14.82 | finding: no n-gram stall left - the DCHAIN=2 window is GPU-bound |
| 52 | 17:20 | draft head (output exact: the verifier decides): --mtp-q4 head (Q4_0 copy of the 106K-token draft head, 122 MiB instead of 415) / STRATA_MTP_FULL_HEAD=1 (all 248K) / --mtp-draft-vocab draft_vocab_en.bin (40.5K) | q4h 14.48-14.49 ms, 1.67 tok/window, 115.05 tok/s; full 15.47-15.50 ms, 1.70, 109.8; en 14.51-14.52, 1.67, 115.0; shas b5d10f93bcfe | ctl 14.83-14.85 (112.5) both sides | q4h KEEP (+2.3%, no acceptance loss on the essay); en not taken (non-English drafts); full head slower |
| 53 | 17:35 | --mtp-q4 all (draft layer projections + head as Q4_0) vs head only; code prompt (profcode.py, 7,004 tokens) ctl / q4h / q4all | essay 14.48-14.49 ms (q4all) vs 14.45-14.48 (q4h); code 14.92 ms, 1.91 tok/window, 127.9 tok/s both | code ctl 15.24-15.27 (125.4), same acceptance and sha 21faebd81cca | q4h confirmed on code (+2%); q4all adds nothing - not taken |
| 54 | 01:40 | A/B (chain c4: best, q4h, best, q4h, best): v12-q4h = v10-ctl + bin-v12 + TGCU_TS_G=32 + --mtp-q4 head | decode 0/8k/32k 105.3/104.3/100.2 and 106.9/104.4/100.1; prefill 8k/32k 1,125/1,293 | best (v10-ctl) 98.5/98.9/98.2, 100.3/101.0/94.1, 100.0/99.9/95.4; prefill 1,124-1,126/1,292-1,293 | ACCEPT (+6% 0-ctx, +4% 8k and 32k, beats all three controls, prefill unchanged) |
| 55 | 02:35 | QUALIFY v12-q4h (final.sh q12, gates, turns) | needles exact 8K..499K (40129, 54707, 26446, 50062, 12599); sweep C1 0/8k/32k 105.6/104.3/100.8, prefill 8k/32k 1,202/1,290, C2 8k 104.0/stream; reasoning 130 ok, tools KX-48213 ok, vision 'KIWI 4821'; 4-turn shas = v7-all; greedy sha b5d10f93bcfe | | PROMOTED: best-config.json = v12-q4h (previous: configs/best3-config.json); pi-serve.json regenerated |
| 56 | 04:30 | A/B (chain c5) + QUALIFY: --mtp-window 4096 on v12-q4h (the drafter's attention window; output exact) | decode 0/8k/32k 105.7/103.7/98.6 and 106.7/102.4/103.0; prefill 8k/32k 1,240/1,761 and 1,243/1,762; needles exact 8K..499K; sweep C1 8k prefill 1,381, 32k 1,755; greedy sha b5d10f93bcfe | best 104.9/105.0/98.8, 105.6/102.2/96.9, 105.7/104.0/100.4; prefill 1,124-1,126/1,292-1,294 | ACCEPT + PROMOTED (prefill +10% 8k, +36% 32k; decode inside noise, worst -1%): best-config.json = v13-mw4096 (previous: best4-config.json) |
| 57 | 16:20 | A/B (chain c6: off, on, off, on): wip/0003 draft_kv BF16 (bin-v14; Prefill::draft_kv writes the draft layer K/V with the drafter BF16 matrices in the batched prompt path; STRATA_MTP_BATCH_BF16=0 = control, old per-chunk drafter pass) | prefill 8k 1,451.0/1,451.6 vs 1,243.4/1,246.0 (+16.6%), 32k 1,864.0/1,867.7 vs 1,759.4/1,763.3 (+6.0%); decode 0/8k/32k 103.6/102.6/98.1 and 105.9/101.8/98.8 vs 106.4/98.0/99.0 and 105.9/101.5/101.3 (inside noise; ms/window identical, 1.56 tokens/window both); control logs "draft kv: declined", candidate does not; greedy essay sha b5d10f93bcfe | ACCEPT (prefill), qualifying as v14-dkv |
| 58 | 17:35 | QUALIFY + PROMOTE v14-dkv (final.sh q14; bin-v14 = best + draft_kv BF16) | needles exact 8K..499K (40129, 54707, 26446, 50062, 12599; prefill 1,231 / 1,798 / 1,867 / 1,776 / 1,618 tok/s, TTFT at 499K 308 s); sweep C1 0/8k/32k decode 106.1/101.6/99.0, prefill 8k/32k 1,676/1,856 (v13 sweep 1,381/1,755); C2/C4 queue as before | v13 sweep | PROMOTED: best-config = v14-dkv (backup best5-config.json, pi-serve-best5.json); pi-serve.json regenerated; gates on pi after chain16 |
| 59 | 18:05 | screen (s15: v14-dkv, cand, cand, v14-dkv): STRATA_DF_PLE=1 (layer 1 PLE post-ops for the window in one pass; parity-tested bitwise) | 14.57-14.58 ms/window, 114.33-114.36 tok/s, sha b5d10f93bcfe | 14.58-14.59 ms, 114.22-114.30 | REJECT (inside noise). Note: layer 1's PLE was not the 0.99 ms hc0-norm cost; v14's DCHAIN=0 profile shows hc0 norm 0.25 ms |
| 60 | 18:15 | screen (s15): --mtp-max-t 3 retest under DCHAIN=2 (2 drafts per window) | 95.6 tok/s, 20.85 ms/window at 1.99 tokens/window (verify 17.86) | 114.2-114.3, 14.58 ms at 1.67 | REJECT (-16%): the third verify row still costs +3.3 ms and the chained second draft +3 ms; a window of 2 stays best |
| 61 | 18:40 | PROFILE prompt path of v14 (STRATA_PREFILL_TIMING=1, 8k + 32k needles) | profiled 467 / 540 tok/s (real 1,451 / 1,866): "host grouping" 66% / 75%; the other phases sum to 5.72 s / 15.1 s vs the real run's whole wall 5.39 s / 16.8 s | | FINDING: the per-layer grouping gap is the profiler's own event cost through the shim, not the real run's; the prompt path is GPU-work bound (EXL3 gate/up GEMMs ~40%, combine 10-25%). Device-side grouping (old lever 2, est. +30-50%) withdrawn |
| 62 | 19:00 | MEASURE: F16 GEMV microbench (kb/f16gemv.cu: Strata's f16_f32_mmvf_rows_kernel verbatim vs rows-per-block 8 and a compile-time-unrolled variant, all loads before the first FMA, RPB 2/4/8/16; graph of 30 x copies > 96 MB, 2 tokens; bitwise check vs the rows kernel) | unrolled RPB 2 fastest on every shape, bitwise = rows kernel: 2048x8192 48.7 -> 42.6 us (690 -> 787 GB/s), 2048x4096 26.8 -> 22.5, 4096x2048 27.2 -> 22.2, 2048x512 7.1 -> 4.8, 512x2048 7.9 -> 5.9; rows kernel at RPB 8 is slower | | finding: the dense projections lose ~0.8 ms/window to a latency-bound dynamic loop; implemented as STRATA_F16_UNR=1 (bin-v15) |
| 63 | 19:20 | screen (s18: v14-dkv, cand, v14-dkv): STRATA_DF_BRANCH=1 (GDN z and a/b projections on side streams beside qkv) | 14.55 / 14.55 ms/window, 114.52-114.56 tok/s, sha b5d10f93bcfe | 14.53-14.56 ms, 114.45-114.67 | REJECT (inside noise: the projections already fill the card) |
| 64 | 17:25 | A/B (chain c7: best, unr, best, unr, best): v15-unr = best (v14-dkv) + bin-v15 + STRATA_F16_UNR=1 (the F16 GEMV of every dense projection, shared expert and head at 2 rows per block with the row length a compile-time constant, all loads before the first FMA; bitwise = the rows kernel) | decode 0/8k/32k 112.6/112.6/105.6 and 111.0/107.8/106.6; prefill 8k/32k 1,450/1,865 and 1,435/1,868; screen 121.3 tok/s, 13.74 ms/window (best 114.5, 14.55), sha b5d10f93bcfe | 104.2/98.9/98.2, 104.8/102.0/95.9, 106.0/106.2/102.5; prefill 1,449/1,867, 1,451/1,867, 1,435/1,869 | ACCEPT (+6.5% decode at 0 ctx, +4-10% at 8k/32k, each candidate beats every control on every decode cell; prefill unchanged); qualify |
| 65 | 18:05 | screen (s20: v15-unr, cand, cand, v15-unr): STRATA_GR_SPLIT=1 (HC down as split-K; not bitwise in general) | 13.74-13.75 ms/window, 121.2 tok/s; essay sha b5d10f93bcfe, code sha 21faebd81cca (both kept) | 13.74-13.81 ms, 120.7-121.3 | REJECT (inside noise) |
| 66 | 18:10 | screen (s20): STRATA_GR_V3=1 (HC read as two kernels, another summation order) | 13.51-13.52 ms/window (-1.7%) but 120.9 tok/s at 1.63 tokens/window; essay sha bbec8641f372, code sha 229469e7d92b (BOTH CHANGED) | 13.74-13.81 ms, 1.67 tokens/window | REJECT: greedy output changes (not lossless), and no tok/s gain on the screen |
| 67 | 19:30 | QUALIFY + PROMOTE v15-unr (code-prompt screen s21c, final.sh q15) | code sha 21faebd81cca kept, 134.6 tok/s (v12 127.9); needles exact 8K..499K (40129, 54707, 26446, 50062, 12599; prefill 1,234 / 1,806 / 1,868 / 1,783 / 1,621, TTFT at 499K 308 s); sweep C1 0/8k/32k decode 110.5/109.0/103.6, prefill 8k/32k 1,672/1,857; C2 8k 107.4/stream | v14 sweep 106.1/101.6/99.0, 1,676/1,856 | PROMOTED: best-config = v15-unr (backup best6-config.json, pi-serve-best6.json); pi-serve.json regenerated |
| 68 | 20:10 | MEASURE: F16 GEMV microbench v2 (kb/f16gemv2.cu): unrolled kernel at 1 row per block, and load hints (L1::no_allocate; + L2::256B prefetch); all bitwise = rows kernel | vs shipped unr RPB 2: RPB 1 + L2 256B 41.9 / 21.6 / 21.8 / 4.46 us (2048x8192 / 2048x4096 / 4096x2048 / 2048x512: -1..-7%); 512x2048 best at RPB 2 + L2 256B 5.52 (-6%) | | finding: ~0.12 ms/window more; built as STRATA_F16_UNR=2 (bin-v16) |
| 69 | 20:20 | screen (s22: v15-unr, cand, cand, v15-unr, + code prompt): EXL3 A4 library (kernel A at 4 tiles per warp, B at 2; hash-identical) on v15-unr | essay 13.67-13.69 ms/window (121.8-121.9 tok/s), code 14.01 (1.90 tokens/window); shas b5d10f93bcfe / 21faebd81cca | essay 13.74-13.76 (121.1-121.3), code 14.15 | small win (-0.5% essay, -1.0% code; each candidate beats both controls): A/B combined with #68 |
| 70 | 20:30 | PROFILE v15-unr (DCHAIN=0, VERIFY_PROFILE) | 13.57-13.61 ms/window GPU: GDN qkv 1.28 (was 1.45), z 0.67 (0.79), out-proj 0.71 (0.86); QSA q 0.61 (0.67), out 0.24 (0.29); shared+quant 2.21+0.72 (2.40+0.78); head 1.15; hc reads unchanged (hc0 0.25+0.35+0.43 GDN, hc-read1+router 1.38+0.46) | | dense GEMVs -0.8 ms as the microbench said; what is left: EXL3 experts ~3.2, HC reads ~3.2, dense ~4.0, head 1.15 |
| 71 | 21:15 | screen (s23/s23c: ctl, u2, u2a4, ctl) + A/B (chain c8: best, u2a4, best, u2a4, best): v19-u2a4 = v15-unr + bin-v16 + STRATA_F16_UNR=2 + EXL3 A4 library; v19-u2 = without A4 | screen essay ms/window u2 13.58-13.60, u2a4 13.53 / code u2 14.02, u2a4 13.88-13.89; shas b5d10f93bcfe / 21faebd81cca; A/B decode 0/8k/32k 112.4/110.8/108.2 and 112.4/102.4/107.0; prefill unchanged | screen ctl (bin-v16 UNR=1) 13.74-13.75 / 14.14-14.15; A/B 110.5/109.8/106.4, 110.5/106.2/103.5, 114.4/109.5/102.3 | ACCEPT on the screen (-1.6% essay, -1.9% code window time, both candidates' runs inside the bracket of controls; output bitwise so tok/s = tokens/window / window time); the ab.sh panel (+/-3% noise) cannot resolve 1.7% and shows no regression beyond its noise (medians +1.7% / -1.8% / +3.4%). Stacked with #72 before qualifying. Note: for bitwise-identical kernel changes the bracketed greedy screen is the precise A/B (window times repeat to 0.01 ms) |
| 72 | 21:50 | screen (s24/s24c: ctl, up, up, ctl; bin-v17): STRATA_HC_UP_PRE=1 (HC up kernel with the warp's 8 row loads and epilogue inputs issued before the first dot; bitwise) on v19-u2 | essay 13.72 ms/window, code 14.15; shas kept | 13.58-13.60 / 13.99-14.00 | REJECT (+1% slower: the multi kernel's loads already overlap; 8 x uint4 + 40 epilogue registers cost occupancy). Kept off in the source |
| 73 | 22:40 | QUALIFY + PROMOTE v19-u2a4 (final.sh q16; gates on pi: gates_extra.py logs/kiwi.png, turns.py x2) | needles exact 8K..499K (40129, 54707, 26446, 50062, 12599; prefill 1,228 / 1,796 / 1,867 / 1,781 / 1,622, TTFT at 499K 308 s); sweep C1 0/8k/32k decode 110.9/113.4/106.8, prefill 8k/32k 1,676/1,857; C2 8k 107.1/stream; gates: reasoning ok (130), tools KX-48213, vision 'KIWI 4821', TURNS 7856163792:187 4228176053:168 5249a9b6a3:130 1236d045bd:98 twice | v15 sweep 110.5/109.0/103.6 | PROMOTED: best-config = v19-u2a4 (backup best7-config.json, pi-serve-best7.json); pi up on it |
| 74 | 23:20 | screen (s25/s25c: best, cand, cand, best): STRATA_MMVF_ROWS=1 (BF16 rows GEMV: the drafter's exact BF16 projections, layer 1's PLE) on v19-u2a4 | essay 13.70-13.72 ms/window, code 14.05-14.06; shas kept | 13.53-13.56 / 13.88-13.90 | REJECT (+1.2% slower). The drafter is ~240 MB a step (dense 107 MB BF16, Q4 head 122 MiB, ~10 MB experts): ~0.5 ms of the window, so its GEMVs are not a lever |
| 75 | 23:55 | screen (s26/s26c: best, cand, cand, best): STRATA_FUSE_HEAD_GR=1 (the last hyper-connection read fused with the head) on v19-u2a4 | essay 13.52-13.54 ms/window, code 13.88-13.89; shas kept | 13.52-13.56 / 13.84-13.86 | REJECT (inside noise). Third lever in a row without a gain (#72, #74, #75): PLATEAU of the in-scope levers, STATUS at the end |

Build trap found at #23-#25: build/host.q4.ninja has no header dependencies. A changed header (verify.hpp, mtp.hpp) left
generate.cpp compiled against the old class layout: the first v4 build accepted no drafts at all (1.01 tokens/window, the
text unchanged because it degrades to plain greedy decode). After any header change, touch every file that includes it
(directly or through coupled_draft.hpp) before ./build.sh host. src/ is now a local git repo (commits per step).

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

## STATUS of best2 (superseded 2026-12-06: see the STATUS at the end)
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

## STATUS (2026-12-06, best = v19-u2a4; plateau of in-scope levers declared after #72, #74, #75)
Best: configs/best-config.json = v19-u2a4 = bin-v16 (engine sha256 fd29f43f..., src commit 955cf38 on the local git in
src/) + STRATA_F16_UNR=2 + the EXL3 A4 library (exl3-q4lite/strata_m4/libstrata_exl3_a4.dylib, STRATA_EXL3_A4=1) on top of
v12-q4h (DCHAIN=2, TS_C/TS_G=32, --mtp-q4 head) + --mtp-window 4096 + the draft_kv BF16 batched path. pi serves it
(configs/pi-serve.json, 127.0.0.1:8097, model qwen4-35B). Backups: best2..best7-config.json, pi-serve-best5..7.json.

| metric | baseline v1b | best2 (start of this climb) | now (v19-u2a4) | ceiling | how measured |
|---|---|---|---|---|---|
| decode C1, 0 ctx | 49.5 | 67.6 | 110.9 (+64% vs best2) | ~255 tok/s BW floor at a 2-token window | final.sh sweep, median of 6, prose, thinking off |
| decode C1, 8k | 49.3 | 69.1 | 113.4 (+64%) | | sweep, median of 3 |
| decode C1, 32k | 47.2 | 66.6 | 106.8 (+60%) | | sweep, median of 3 |
| prefill 8k | 1,057 | 1,191 | 1,676 (+41%) | ~6,200 tok/s | sweep, median of 3, cold unique prompts |
| prefill 32k | 1,159 | 1,282 | 1,857 (+45%) | | sweep |
| greedy essay / code | - | 76 (best2 era) | 123.4 / 136.9 tok/s (13.53 / 13.88 ms per window at 1.67 / 1.90 tokens) | | screen.sh / screen2.sh |
| context | 500,480, needle exact | same | same: needles exact at 8K/32K/128K/250K/499K, TTFT at 499K 308 s | | ladder |
ab.sh panel (the A/B harness, noisier): best2 ~70/67/65, now ~112/107/108 (0/8k/32k). Gates on the promoted server:
reasoning split, tools round trip, vision, 4-turn greedy shas identical (#73).

What gave the gains, in order: DCHAIN=2 (verify window staged and launched on the card behind the draft) + the copy
engine's time slice 32 us (#36-#41, +11%); compute-group time slice 32 us (+2.2%) and a Q4_0 draft head (+2.3%); the
compile-time-unrolled F16 GEMV (#62/#64, +6.5%, bitwise); its 1-row/L2-prefetch form + EXL3 A4 (#68-#71, +1.7%);
prefill: --mtp-window 4096 (+10% / +36%) and the draft_kv BF16 batched path (#57, +17% at 8k).

What limits further gains (GPU stages of v15-unr, #70, ms per 13.6 ms window):
- EXL3 routed experts ~3.2 ms (pre + kernel A in "shared+quant", kernel B in "copy+combine"): the trellis decode is
  compute bound, 227 GB/s of expert bytes at 2 rows (#43); tile/register variants gave <= 1% (#44-#46, #50, #69).
- hyper-connection reads ~3.2 ms: 80 dependent norm -> down -> up chains of ~30-40 us; every bitwise variant (#47 fast
  up, staged down on 65 blocks; #65 split-K; #72 hoisted up loads) is noise or slower; the faster v3 read changes greedy
  output (#66).
- dense 16-bit GEMVs ~3.9 ms at 770-800 GB/s and the head 1.15 ms at ~880 GB/s: at the measured bandwidth floor.
- ~1,450 launches per window at ~1 us (#28); the drafter ~0.5 ms (#74); a second draft costs more than it gains (#60).
- prefill is GPU-work bound (#61: the profiler's "host grouping" is its own event cost); the EXL3 prompt GEMMs are ~40%.

Remaining levers, ranked (value / cost):
1. EXL3 decode MoE kernels A+B (84 us/layer at 2 rows; ~40 us at 50% of bandwidth): est. +8-12% decode; large (kernel
   work in the vendored exllamav3 coop kernel, must stay hash-identical or be qualified as lossless).
2. A better drafter (acceptance 1.67 / 1.90 tokens per window): each +0.1 token ~ +6%; training, out of scope here.
3. HC read: the norm folded into the down kernel (each block recomputes rs in the same order; bitwise): est. +1-2%, medium.
4. Launch count: fuse the small QSA/GDN kernels (k/v norm-rope, appends, copies): est. +2-3%, medium.
5. Prefill: EXL3 prompt gate/up GEMM kernel: est. +20-30% prefill, large.
Not levers (measured): host grouping on the device, DF_PLE, DF_BRANCH, BF16 rows for the drafter, FUSE_HEAD_GR, a third
verify row, timeslices beyond 32 us.

## Climb resumed 2026-12-06 (user: speed climb the 3090) - lossy-but-labelled dense precision
| # | time | experiment | candidate | control | verdict |
|---|---|---|---|---|---|
| 76 | 23:47 | q8conv.py: dense-q4lite-q8.gguf (271 GDN/QSA/indexer/shared-expert/head matrices F16 -> Q8_0, ggml reference rounding; others byte-identical; rel err ~0.6%) + head-q8.gguf | | | artifact |
| 77 | 23:58 | screen s27 (best, q8dh, q8d, q8h, best): Q8_0 dense GGUF and/or Q8_0 LM head | q8h: 12.95/12.96 ms/window, 125.9 tok/s essay (1.63 tok/window); q8d: 13.54, output identical to best | best 13.52/13.57, 123.3 | q8d had NO effect: --canonical-dense serves the dense matrices from the pack 16-bit copy (only 2 tensors came from the GGUF). Q8 head: -4.2% window time, +2.2% essay decode. KL pending |
| 78 | 00:05 | screen s28: native Q8_0 dense (no --canonical-dense) | BOOT FAIL: "native dense: incompatible matrix blk.0.attn_qkv.weight" - the loader only attaches a native matrix over a quantized pack tensor | | fix in bin-v18 |
| 79 | 00:15 | bin-v18 = src + STRATA_NATIVE_OVER16=1 (native_dense.cpp: a native GGUF matrix may replace an exact 16-bit canonical one; the canonical copy is then not loaded, so canonical_of() is false and decode takes native_mmvq). screen s29 (q8h, q8dn, q8dnp, q8h) | q8dn (Q8_0 dense native + Q8_0 head): 11.80/11.83 ms/window, 138.5/138.2 tok/s essay (1.63 tok/window); q8dnp (+STRATA_Q8_PACKED=1): 12.17, 134.3 | q8h 12.95/12.96, 125.9; best (s27) 13.52, 123.3 | q8dn -12.7% window vs best; packed REJECT. A/B panel queued (#81) |
| 80 | 01:30 | QUALITY (omarchy, sealed 25x2048 panel, exllamav3 KLD harness): MCG3 (16-bit non-experts, same F16 values as the mini dense GGUF) with the 251 natively-served matrices (GDN qkv/z/out, QSA q/k/v/o, shared expert x3, LM head) rounded through Q8_0 exactly as q8conv.py | KLD 0.0228, top-1 95.16%, top-5 99.84%, PPL 2.613 | MCG3 published: 0.0229 (CI 0.0188-0.0279), 95.26%, 99.85%, 2.616 | Q8_0 weight rounding is inside panel noise. Not covered: the native kernel's q8_1 activation rounding (mini only; Strata's prompt path cannot dump per-position logits for a native pack) |
| 81 | 00:20-01:45 | A/B panel (c31/c32: best, q8dn, best, q8dn, best; one busy-refusal retried after boot.sh learned to wait up to 3 min for idle) | decode 0/8k/32k 127.3/125.5/122.8, 129.3/125.9/121.3; prefill 8k/32k 1,439/1,811, 1,441/1,814 | 113.1/113.5/102.3, 113.0/107.2/108.2, 112.1/108.8/104.9; prefill 1,452-1,464 / 1,865-1,870 | ACCEPT v25-q8dn (labelled lossy, #80): decode medians +13.5% / +15.5% / +16.3%, every candidate beats every control on every decode cell; prefill -1.1% / -2.9% (inside the 3% rule). Promoted: best-config.json + pi-serve.json (backups *-best8) |
| 82 | 02:10 | q8conv.py Q8HC=1: dense-q4lite-q8hc.gguf (+162 hyper-connection down/up + output_hc matrices F16 -> Q8_0, 433 total). screen s33 (q8dn, hcq8, hcq8i, q8dn): v26-hcq8 = best + q8hc GGUF + STRATA_HC_Q8=1 (verify HC read from the GGUF Q8_0 rows) | hcq8: 11.33 ms/window, 145.4 tok/s essay; hcq8i (+HC_Q8_INJECT): same as hcq8 (inject rows are F16, no-op) | q8dn 11.85, 138.0 | -4.4% window. A/B queued (#83) |
| 83 | 02:20-03:40 | A/B panel c34 (best, hcq8, best, hcq8, best) + QUALITY (omarchy sealed panel: q8simhc-mcg3, the 413 natively-served matrices incl. HC rounded through Q8_0) | decode 0/8k/32k 133.3/125.8/121.9, 135.8/127.6/126.8; prefill 8k/32k 1,432/1,804, 1,439/1,813. KLD 0.0235, top-1 95.23%, top-5 99.83%, PPL 2.617 | 128.7/123.2/117.8, 128.8/127.0/116.4, 129.8/122.9/119.4; prefill 1,420-1,447 / 1,812-1,814. q8dn KLD 0.0228 | ACCEPT v26-hcq8 (labelled lossy): decode medians +4.5% / +2.8% / +5.5% (0ctx and 32k: every candidate beats every control; 8k: hcq8-a 125.8 < best-b 127.0, median still up); prefill within 0.5%; KLD +0.0007, inside the MCG3 CI 0.0188-0.0279. Promoted: best-config.json + pi-serve.json (backups *-best9) |
| 84 | 03:05-04:20 | A/B panel c35 (best, pf4k, pf3k, best): --prefill 4096 / 3072 on v26-hcq8 (the Q8 dense/HC GGUF freed ~2.6 GiB; row 4 had rejected 3072 on the F16 build for pushing experts out) | pf4k: prefill 8k/32k 1,064/1,539, decode 135.8/130.4/129.6; pf3k: 1,202/1,733, decode 133.0/130.4/122.0 | best: 1,391/1,813 and 1,442/1,814; decode 132.4/127.4/121.9, 132.4/130.6/124.7 | REJECT both: prefill -26% / -17% at 8k with every expert still resident, so the chunk size is not what limits prefill (larger chunks cost more than they save in the EXL3 prompt GEMMs/attention); decode differences are not the target and inside the panel spread |
| 85 | 05:00-06:10 | QUALIFY v26-hcq8 = best-config (qual26.sh: final.sh q26 + turns.py x2 + gates_extra on pi-serve) | needles exact at 7,820 / 31,432 / 127,942 / 249,974 / 498,943 prompt tokens (40129, 54707, 26446, 50062, 12599; TTFT 316 s at 499K, 1,578 tok/s); sweep C1 decode 0/8k/32k 134.0 / 129.3 / 124.2, C2 8k 126.5/stream, C4 8k 128.7/stream, C2 32k 125.4/stream; prefill 8k/32k 1,623 / 1,801, TTFT 0-ctx 0.71 s; reasoning ok (130), tools ok (KX-48213), vision 'KIWI 4821' exact; 4-turn shas identical across two runs (7c8302406b bdb7c52331 245c4555a0 9f3952c63e) | q16 (v19-u2a4): decode 110.9 / 113.4 / 106.8, prefill 1,676 / 1,857 | QUALIFIED: decode +20.8% / +14.0% / +16.3%, prefill -3.2% / -3.0% (labelled: Q8_0 dense + HC + head, KLD 0.0235 vs 0.0229 sim). Runs: runs/2026-12-06-speed-bench-q26{,-ladder} |
