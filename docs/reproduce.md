# Reproduce

What was run, on what, and what was not re-run from this repository.

## 0. Hardware and software as measured

| item | value |
|---|---|
| host | Mac mini M4, 10 cores, 16 GB, macOS 26.6.2, internal SSD |
| dock | tinygrad Chestnut (ASM2464, PCIe Gen3 x2 behind USB4), custom firmware |
| card | GeForce RTX 3090 24 GB, power limit and clocks at their defaults |
| link | host to device 386 MB/s, device to host 350 MB/s (64 MiB copy, `bench/smoke.py`) |
| device compiler | nvcc 13.4, `-arch=sm_86`, in the `strata-cuda` Docker image (colima on the mini) |
| host compiler | Apple clang (Command Line Tools), ninja |
| engine | Strata `fb58e0dbc8399662c0e47c76578c6e878b14f6cf` + `patches/strata/0001`, `0002`, `0003`; binary sha256 `003d06c7c817e3b8b0dcbc81496354dc92f7850fec97a4f5383540d43ee0d9c1` (the 2026-12-05 recipe's, without 0003: `0058af0f89cb72dc03ada21243f5f0e3df10c0938c888681143d92765b320acb`) |
| EXL3 library | `exl3/strata_m4/build_a4.sh`: `libstrata_exl3_a4.dylib` sha256 `58d6dcdc1ea691b528e1a4140e2489d77597ad3bc051378a054a920714754b96` (`exl3_strata_a4.fatbin` `53b8486d778ae866a8098fd83114691c15edc4bf1fa0ec1fcb4ae08bc187b157`) |
| weights | `0xSero/Qwen4-35B-A3B-EXL3-MCG3` @ `893b386483abe42e0e8533c3b0456567daf99c0a` |

## 1. The rig (not re-run here)

The dock, the patched tinygrad NV backend, the `tgcu` CUDA-runtime shim and the `strata-cuda` image are those of
[qwen38-flash-next-3090-usb-offload](https://github.com/sybil-solutions/qwen38-flash-next-3090-usb-offload) at commit
`fa41f7c`; follow its `docs/reproduce.md` for them. The mini had this rig installed before this work. Its shim has moved
on since that commit: `patches/shim/0001-shim-since-fa41f7c.patch` is the difference in `tgcu.py`, `tgcudart.cpp` and
`tgcu_api.py` between that commit and the files that served these runs. That patch was produced by `diff`, not applied
to a clean checkout here.

## 2. Weights

```sh
hf download 0xSero/Qwen4-35B-A3B-EXL3-MCG3 --revision 893b386483abe42e0e8533c3b0456567daf99c0a --local-dir $DATA/model
```

60.2 GB. The files on the mini were copied from the conversion host, not downloaded; their sha256 sums
(`results/weights-sha256.txt`: the five shards, `ngram_embedding.safetensors`, `ngram_aux.safetensors`, the config,
index, tokenizer and chat template) equal the Hugging Face revision's.

## 3. Runtime pack (not re-run here)

The engine does not read the safetensors directly. The conversion campaign built these on a Linux host with the
scripts in `pack/` and Strata's own tools; the script arguments are below, the receipts are next to the scripts, and
the exact command lines of the GGUF conversion and the dense pack were not recorded.

| file under `$DATA` | size | made by |
|---|---|---|
| `pack/experts.bin`, `pack/exl3_experts.txt` | 12.2 GB | `pack_exl3_artifact.py --model model --manifest M --out pack --text-only`: the routed experts' trellis, suh and svh bytes, copied without decoding (10,240 blobs of 1,195,008 bytes) |
| `pack/dense.bin`, `pack/index.txt`, `pack/tokenizer` | 5.7 GB | `prepare_dense_hf.py --model model --out dense-hf --manifest M`, Strata's HF-to-GGUF converter, then Strata's pack tool (404 tensors converted exactly, max error 0) |
| `dense-q4lite-f16.gguf` | 5.7 GB | the same GGUF, read with `--native --canonical-dense` |
| `mtp-rt/` | 0.4 GB | `pack_exl3_artifact.py --mtp-only`, then `pack_mtp_runtime_exact.py --model model --root R --out mtp-rt` |
| `head-f16.gguf` | 1.0 GB | `head_f16_from_artifact.py --model model --out head-f16.gguf` |
| `dense-q4lite-q8hc.gguf` | 3.6 GB | `Q8HC=1 python pack/q8conv.py dense-q4lite-f16.gguf dense-q4lite-q8hc.gguf` (run here, 2026-12-06): 433 matrices F16 to Q8_0 (dense projections, shared expert, hyper-connection down/up, `output_hc`), every other tensor byte-identical. The script imports `tools/gguf_reader.py` from the patched Strata tree at `~/q4speed/src` |
| `head-q8.gguf` | 0.5 GB | `python pack/q8conv.py head-f16.gguf head-q8.gguf` (run here) |
| `embd-qwen4-bf16.gguf` | 1.0 GB | `embd_bf16_from_candidate.py --model model --out embd-qwen4-bf16.gguf` |
| `mmproj-qwen4-f16.gguf` | 0.9 GB | the vision tower as GGUF (Strata's converter) |
| `expert-profile.bin` | 84 KB | routing-frequency profile; every expert is resident, so it only orders the fill |

The n-gram table is read in place from `model/ngram_embedding.safetensors` (`--ple-gguf ... --ple-io direct`).

## 4. Engine

```sh
git clone https://github.com/Niko1221/Strata src && cd src
git checkout fb58e0dbc8399662c0e47c76578c6e878b14f6cf
git apply ../patches/strata/0001-exl3-tgcu-q4lite-port.patch
git apply ../patches/strata/0002-qwen4-35b-a3b-fixes-and-speed.patch
git apply ../patches/strata/0003-native-q8-dense-dchain-f16-unroll-draft-kv.patch
```

Checked here: an archive of `fb58e0d` with 0001 and 0002 applied is file-for-file the base of the mini's source tree (apart from
`.gitignore`), and 0003 is the difference between that base and the tree `bin-v18/strata` (sha256 above) was built from;
0003 applies cleanly on top. For the 2026-12-05 recipe: an archive of `fb58e0d` with both patches applied is file-for-file the tree that binary was built
from (the only differences are one upstream data file the port does not carry and a log directory).

Build, as on the mini (`build/build.sh`): the device fatbins with `ninja -f device.ninja` inside the `strata-cuda`
container, then the host objects and the link with `ninja -f host.q4.ninja` under clang. The two ninja files are in
`build/` as templates; they name the directories of the mini's build (`@HOME@`, `@ROOT@`, `@DATA@` stand for its home,
working and data directories) and were written for it by the port's build script, so on another machine they need those
paths created or the files regenerated. The EXL3 device modules and host arms build with `exl3/build.sh` and
`exl3/strata_m4/build.sh`; the best config loads `libstrata_exl3_a4.dylib` from `exl3/build.sh exl3_strata_a4` then
`exl3/strata_m4/build_a4.sh`. The config expects the engine at `$ROOT/bin-v18/strata`. Not checked here: a build on a second machine.

## 5. Serve

```sh
configs/render.sh best-config $HOME/q4speed $DATA      # writes $HOME/q4speed/configs/best-config.json
cd $HOME/q4speed && ./boot.sh $HOME/q4speed/configs/best-config.json best    # bench/boot.sh: starts the server on 127.0.0.1:8097
```

Ready in about 100 s (17.6 GB go to the card over the dock). The server is OpenAI-compatible; the model id is
`qwen4-35b-a3b-exl3-mcg-k3-q4lite`. Stop it with SIGTERM (`kill -TERM $(cat logs/serve.pid)`); after a crash or a
forced kill run `bench/recover.sh` before the next start.

The config's `vision.max_tokens` is the image-token budget of the vision tower, not a limit on generated text. No
request in the harness sets an output cap.

## 6. Measure

```sh
./sweep.sh LABEL           # the standard table: 0-context C1, 8k C1/C2/C4, 32k C1/C2
./ab.sh LABEL              # the climb's A/B panel: 0-context C1 x6, 8k C1 x3, 32k C1 x1 -> ledger.jsonl
./abchain.sh TAG cfg:label ...   # boot each config and run ab.sh, for control - candidate - control chains
python bench.py ladder --task needle --temperature 0 --sizes 8000,32000,128000,250000,499000 --out RUN_DIR
python gates_extra.py image.png  # reasoning split, tool round trip, image
./pfprof.sh TAG cfg ...          # prompt-path phase times (configs with STRATA_PREFILL_TIMING=1; timings are inflated)
```

Prompts are unique (a nonce and a random slice of public-domain prose), so no cell reuses a prefix. Prefill is prompt
tokens over time to first token; decode is (completion tokens - 1) over the time from the first to the last token.

## 7. Which number comes from where

- The tables in the README: `bench/sweep.sh` and the ladder, thinking off, medians, this repository's harness.
- The registry proof (`tps`, `prefill`): the registry lab's gates (`lab/lab.py try --on endpoint`), thinking on, the
  first 30 s after the first token. The two are not comparable.
- KL divergence and top-1 agreement of the weights: the conversion campaign's panel, not measured here.
