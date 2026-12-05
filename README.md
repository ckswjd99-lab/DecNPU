# DecNPU

LLM decoding on the Hexagon NPU of mobile SoCs. During a decode step a single DMA thread streams all weights (and K/V
records) from DRAM into a stream buffer in VTCM while the HVX/HMX worker threads consume them; an offline scheduler
chooses the transfer order and the buffer layout of each model and context length.

Tested devices: Galaxy S25+ (Snapdragon 8 Elite, Hexagon v79) and OnePlus 12 (Snapdragon 8 Gen 3, Hexagon v75).
Models: Qwen3 (0.6B / 1.7B / 4B), Qwen3.5 (0.8B / 2B / 4B), Llama 3.2 (1B / 3B), Q4_0 GGUF.

## Layout

| Path | Contents |
|---|---|
| `runtime/llama.cpp` | llama.cpp (base commit `c83f305`, trimmed to what `llama-completion` needs) with the DecNPU Hexagon backend in `ggml/src/ggml-hexagon` (host side: `ggml-hexagon.cpp`, `md-plan.cpp`; NPU side: `htp/`) |
| `runtime/build.sh` | build script (Android arm64 host libraries + HTP v75 / v79 skels) |
| `sched/ms` | scheduler model: decode graph, machine model, simulator, plan search |
| `sched/tools/plan2file.py` | runs the scheduler for a GGUF model and context length and writes a plan file |
| `sched/tools/op_order.py`, `op_johnson.py`, `op_peak.py` | transfer-order scheduling over a decode batch manifest (stall-minimising and buffer-peak-minimising orders) |
| `sched/tools/schedir` | schedule IR, table / arena generators and the static source checks used by the build |
| `sched/chips`, `sched/devices` | chip and device descriptions (thread counts, VTCM size, DRAM bound, hazards, kernel variants) |
| `sched/calib`, `sched/profile`, `sched/variants` | measured calibration data the scheduler model reads |
| `sched/examples` | decode batch manifests of Qwen3.5-4B (n_kv 1024) on both chips, inputs of the order passes |

## Build

Requirements: Android NDK r29, Hexagon SDK 6.6.0.0 with Hexagon tools 19.0.07, CMake >= 3.22, Ninja, Python 3.10+.
The SDK is not part of this repository; the build points to it through environment variables.

```sh
export ANDROID_NDK=/path/to/android-ndk-r29
export HEXAGON_SDK_ROOT=/path/to/hexagon/6.6.0.0
# optional: export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.07
runtime/build.sh
```

Alternatively `DOCKER=1 runtime/build.sh` builds inside the public `ghcr.io/snapdragon-toolchain/arm64-android:v0.7` image.
Outputs (in `build-android/`, or `$BUILD_DIR`): `bin/llama-completion`, the host libraries `bin/lib*.so`, and the NPU skels
`ggml/src/ggml-hexagon/libggml-htp-v75.so` / `libggml-htp-v79.so`. Before compiling, the script runs static checks of the
NPU sources (DMA / cache rules, cross-thread handoff fences, VTCM reserve layout); `SKIP_CHECKS=1` skips them.

## Generate a plan

A plan is a JSON file with every runtime decision (thread roles, stream-buffer size and VTCM partition, descriptor
shapes, kernels, fusions, step options). The scheduler builds one from the model file:

```sh
python3 sched/tools/plan2file.py --schedule --gguf Qwen3-0.6B-Q4_0.gguf --n-kv 1024 --arch v79 -o plan.json
```

`--arch v75` targets the OnePlus 12. The scheduler compiles a small host helper with `gcc` (set `MEMSCHED_BUILD` to choose
its build directory).

Transfer order of a decode batch: `GGML_HEXAGON_MDMANIFEST=manifest.txt` makes the runtime write the batch manifest (op list
with tensors and buffers); the order passes work on that manifest:

```sh
M=sched/examples/manifest_qwen35-4b_1024_v79.txt     # Qwen3.5-4B, n_kv 1024, S25+
python3 sched/tools/op_order.py $M --chip v79 --order order.txt     # stall-minimising list schedule
python3 sched/tools/op_johnson.py $M --chip v79 --json order.json   # Johnson-rule schedule with a finite buffer
python3 sched/tools/op_peak.py $M v79                               # buffer-peak-minimising order of the gated-delta-net layers
```

## Run

Copy `llama-completion`, the host libraries and the skel of the target (`libggml-htp-v79.so` or `libggml-htp-v75.so`)
to the phone, then:

```sh
export LD_LIBRARY_PATH=/data/local/tmp/decnpu/lib ADSP_LIBRARY_PATH=/data/local/tmp/decnpu/lib
GGML_HEXAGON_MDPLAN=plan.json ./llama-completion -m model.gguf -f prompt.txt -c 1024 -b 1024 -ub 1024 -n 128 \
    -t 6 -ngl 99 -dev HTP0 -fa on --temp 0 --ignore-eos -no-cnv
```

The configuration comes from the plan; the runtime validates it against the loaded model and refuses an inconsistent plan.
For Qwen3.5-4B use `-b 256 -ub 256` (the logits buffer is `n_batch x vocab x 4` bytes and must leave room for the lm_head
in the decode batch).
Environment variables:

| Variable | Meaning |
|---|---|
| `GGML_HEXAGON_MDPLAN` | plan file (required for the DecNPU decode path) |
| `GGML_HEXAGON_MDORDER` | explicit order of the decode node list (file: `N <count>` followed by the node indices) |
| `GGML_HEXAGON_MDMANIFEST` | write the decode batch manifest to this file (input of the order passes) |
| `LLAMA_MDQGATE`, `GGML_HEXAGON_MDGDNHG`, `GGML_HEXAGON_MDASPLIT` | graph splits of the Qwen3.5 gated-delta-net and attention layers used by scheduled orders |
| `GGML_HEXAGON_MDOPSCOPE`, `GGML_HEXAGON_MDPERTHREAD` | ablations: operator-scoped transfers / per-thread weight DMA instead of the single DMA thread |

TPOT is printed by `llama-completion` (`eval time`). For stable numbers keep the phone at a fixed state (not charging,
cool) and pin the DDR frequency where the device allows it.

## License

MIT, see `LICENSE`. `runtime/llama.cpp` is derived from llama.cpp (MIT, `runtime/llama.cpp/LICENSE`).
