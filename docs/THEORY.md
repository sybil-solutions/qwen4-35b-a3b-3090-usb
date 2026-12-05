# THEORY - ceilings for Qwen4-35B-A3B (EXL3 MCG K=3 experts, 16-bit rest) on one RTX 3090 behind the Chestnut USB dock

Machine: Mac mini M4 (10 cores, 16 GB) -> USB4 -> tinygrad Chestnut (ASM2464, PCIe Gen3 x2 behind USB) -> RTX 3090 24 GB.
Engine: Strata 0.1.41 lineage with the EXL3 expert pack and the tgcu CUDA shim (tinygrad NV backend over USB).
Measured link: host->device 386 MB/s, device->host 350 MB/s (64 MiB copy). Card memory bandwidth: 936 GB/s (spec).

## Bytes on the card (all weights resident, nothing streams while serving)
| part | size |
|---|---|
| per-layer dense (GDN/QSA/shared/hyper-connection, F16/BF16), 40 layers | 3.36 GiB |
| LM head (F16, 248,320 x 2,048) | 0.95 GiB |
| routed experts, EXL3 MCG K=3: 10,240 blobs x 1,195,008 B | 11.40 GiB |
| MTP draft layer + draft head (106,299 tokens) | ~0.5 GiB |
| KV, q4_0, 500,480 tokens x 10 QSA layers x 2 KV heads x 256 x (K+V) x 4 bit | ~2.4 GiB + scales |
| token embedding (BF16) | host RAM (mapped), not on the card |
| n-gram table (160,003,584 x 128 BF16, 40.96 GB) | read from the SSD per token |

## Decode (one verify window of W tokens, MTP drafts)
Bytes read per window: dense 3.36 GiB + head 0.95 GiB + experts <= 8 x W x 40 x 1.14 MiB (W=6: <= 2.1 GiB)
+ drafter (4 steps x ~0.5 GiB) + KV (2,051 cells x 10 layers, ~10 MiB) = ~8 GiB.
At 936 GB/s: ~110 windows/s; at ~4.5 accepted tokens per window: ~500 tok/s bandwidth ceiling, ~250 tok/s practical (50%).
The trellis decode of the routed experts is compute, not bandwidth: <= 1,920 blobs x 3.15 M weights = 6.0 G weights per window.

## Prefill
FLOPs per token ~ 2 x active params = 2 x (1.8 G dense + 1.0 G routed) = 5.6 GFLOP. FP16 tensor cores, practical 35 TFLOPS
(50% of a measured-class 70 TFLOPS large GEMM): ~6,200 tok/s practical ceiling. On top of the GEMMs every chunk decodes each
distinct routed expert from its trellis once per layer.

## TTFT / startup floors
TTFT floor: one chunk through the card (~1 s for 2,048 tokens) + tokenize. Startup floor: 17.6 GB of pack over the 386 MB/s
link = ~46 s; measured ~95 s to ready.

## KV
0.5 byte/value: 10 QSA layers x 2 x 256 x 2 values = 10,240 values = 5.1 kB per token -> 500,480 tokens = 2.4 GiB.
One full-length sequence fits; a second 500K sequence does not (1.05 GiB free with everything loaded).
