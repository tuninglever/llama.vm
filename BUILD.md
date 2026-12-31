# Building llama.vm (ROCm only)

llama.vm targets one platform: **ROCm (AMD GPUs / APUs), NVMe + RAM + VRAM
unified memory**. There are no CUDA, MLX, or Vulkan builds. The base platform
is an AMD iGPU (HMM unified memory); a discrete ROCm device works through the
RAM staging tier.

## Prerequisites

- CMake 3.18+
- A C++17 compiler
- llama.cpp source tree with prebuilt ggml libraries (`GGML_HIP=ON`)

## Patch llama.cpp

Apply the type-66 stub (needed for UD-Q1_0 quantized models such as Kimi-K3):

```bash
cd /path/to/llama.vm
patches/apply-llama.cpp-patches.sh /path/to/llama.cpp
```

Then rebuild the ggml libraries in your build dir (see below).

## Build

```bash
# Build llama.cpp with ROCm support
cd /path/to/llama.cpp
cmake -S . -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip --target ggml-hip -j

# Build llama.vm
cd /path/to/llama.vm
cmake -S . -B build -DLlamaVM_LLAMA_CPP_DIR=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run tests
ctest --test-dir build --output-on-failure
```

## Run a model

```bash
export LD_LIBRARY_PATH=$PWD/build:/path/to/llama.cpp/build-hip/bin:/usr/local/lib
export GGML_BACKEND_PATH=$PWD/build/libggml-llamavm-gpu.so
export LLAMA_VM_GPU=hip
export LLAMA_VM_VRAM=3G
export LLAMA_VM_GGUF=/path/to/model.gguf

llama-server -m /path/to/model.gguf --device LLAMA_VM_GPU -ot '.*=LLAMA_VM_GPU' \
             -ngl 99 --load-mode none --port 8123
```

## Troubleshooting

- **No ROCm device found:** make sure llama.cpp was built with
  `-DGGML_HIP=ON` and `libggml-hip.so` is in the loader path. There is no
  backend-directory fallback: one build tree, one device family.
- **Device selection:** `--device` must be the wrapper name `LLAMA_VM_GPU`;
  the physical device is chosen by `LLAMA_VM_GPU` (`hip1` = second ROCm
  device). Run `llama-server --list-devices` to see available devices.
- **Window too small:** `LLAMA_VM_VRAM` must cover the largest *plain*
  tensor; a smaller window throws at the first fault. MoE expert tensors are
  paged per-slice and do not need to fit whole.
