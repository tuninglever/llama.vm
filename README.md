# llama.vm — a virtual memory manager for LLM weights (ROCm)

llama.vm runs GGUF models that are **much larger than the available RAM + VRAM**
through llama.cpp, with the memory footprint **dictated by the operator** (a VRAM
window) and a pager — not the OS — deciding what is resident. It is an
experiment on AMD ROCm unified-memory hardware (NVMe + RAM + VRAM): weights
fault from the GGUF file into a user-sized VRAM window, with LRU eviction and
MoE expert-slice paging.

> **Status.** The pager engine is validated standalone (faults / LRU / swap /
> prefetch, both tiers; sharded GGUF up to ~434 GB). The `LLAMA_VM_GPU` weight
> buffer runs a model **larger than the VRAM window** through llama-server on a
> Radeon 890M APU: a 28 GB Qwen3.6-27B Q8_0 through a 3 GiB window (a
> completion took 2.4 s; faults=30760 / evicts=30153). The project is a
> research experiment, not a serving system — see
> [docs/experiment-ladder.md](docs/experiment-ladder.md) for the objectives
> and kill criteria. llama.cpp's `--load-mode mmap` (OS page cache),
> `--n-gpu-layers`, `--cpu-moe`, and `--fit` are all static; none offer a user
> budget with an operator-controlled LRU. That gap is this project.

## Quick Start (ROCm)

```bash
# 1. Clone the repos
git clone https://github.com/ggml-org/llama.cpp.git
git clone https://github.com/ggml-org/llama.vm.git
cd llama.vm

# 2. Apply the llama.cpp patch (ggml type-66 stub for UD-Q1_0 models)
patches/apply-llama.cpp-patches.sh ../llama.cpp

# 3. Build llama.cpp with ROCm
cd ../llama.cpp
cmake -S . -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip --target ggml-hip -j

# 4. Build llama.vm
cd ../llama.vm
cmake -S . -B build -DLlamaVM_LLAMA_CPP_DIR=../llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 5. Run a model through llama-server (file mode: weights fault from the GGUF)
export LD_LIBRARY_PATH=$PWD/build:/path/to/llama.cpp/build-hip/bin:/usr/local/lib
export GGML_BACKEND_PATH=$PWD/build/libggml-llamavm-gpu.so
export LLAMA_VM_GPU=hip
export LLAMA_VM_VRAM=3G
export LLAMA_VM_GGUF=/path/to/model.gguf

llama-server -m /path/to/model.gguf --device LLAMA_VM_GPU -ot '.*=LLAMA_VM_GPU' \
             -ngl 99 --load-mode none --port 8123

# 6. Test the server
curl -s http://127.0.0.1:8123/completion \
     -d '{"prompt":"Hi","n_predict":1,"temperature":0,"stream":false}'
```

## How it works

- **Page table.** Every GGUF tensor is a region split into fixed-size pages
  (default 4 MiB). Pages are the unit of faulting, caching, and eviction.
- **Tiers.** RAM and VRAM are independent caches, each backed by one aligned
  buffer and an arena allocator. On an iGPU the window is host-writable
  (HMM), so the pager reads the file straight into it in one pass and no RAM
  tier is needed; on a discrete ROCm device the RAM tier (default: one
  window) stages copies.
- **LRU + smart eviction.** Each tier keeps an LRU list. When space is needed
  the pager evicts the least recently used victim, preferring victims that
  need no swap write-back and deferring dirty last-copy pages to a second
  pass.
- **MoE expert slices.** `tensor_data_range` faults only the pages covering a
  byte sub-range of a tensor, so a huge MoE expert tensor is paged per-expert
  (per view) rather than pulled in whole.
- **Wrapper batching.** `graph_compute` splits the graph into batches of ops
  whose unique weight tensors fit the window, faults those weights in, and
  computes the batch as one real graph on the inner ROCm backend.

## Environment Variables

| Variable | Meaning |
|---|---|
| `LLAMA_VM_VRAM` | The VRAM window (required; buffer creation fails without it) |
| `LLAMA_VM_GGUF` | Path to the model GGUF (required; first shard for split models). Weights fault from the file at compute time |
| `LLAMA_VM_RAM` | Discrete ROCm only: staging tier for the background prefetch (default: one window; 0 on host-writable iGPU windows) |
| `LLAMA_VM_GPU` | Inner compute backend: `hip` / `rocm` / `auto`, optionally with a device index (`hip1` = second ROCm device). `cpu` is test-only |
| `LLAMA_VM_GGML_PAGE_SIZE` | Pager page size in bytes (power of two ≥ 4 KiB; default 4 MiB) |
| `LLAMA_VM_DEBUG` | `1` enables per-batch pager stats to `/tmp/llamavm_debug.log` |

## Sizing Your Tiers

The `llama-vm` CLI includes a capacity planner that tells you what budget to use for a given model:

```bash
# Compute recommended tier sizes for a model
./build/llama-vm plan /path/to/model.gguf

# With specific available memory
./build/llama-vm plan /path/to/model.gguf --ram 32G --vram 8G
```

Output:
```
tier sizes: ram=28G vram=0G total=28G fits=true
```

Use these numbers to set `LLAMA_VM_RAM` and `LLAMA_VM_VRAM`. If you see a "tier capacity is too small" error, your tier is undersized — use the planner to find the right values. On an iGPU (host-writable window) the pager needs no RAM tier; the planner's RAM figure is for discrete-device staging.

## Key Considerations

- **Window sizing:** `LLAMA_VM_VRAM` must be at least the largest *plain*
  tensor of the model (e.g. `token_embd.weight` / `output.weight`); a window
  below it throws at the first fault. MoE expert tensors are paged as
  per-expert slices, so the window does not need to hold a whole expert tensor.
- **Split models:** Pass the **first shard** to `-m` (and `LLAMA_VM_GGUF`);
  the pager derives the sibling shards itself.
- **Load mode:** Use `--load-mode none`: with mmap (the `auto` default) the
  loader swaps any buft that is a device's host buffer type for the stock CPU
  buft, which would silently disable demand paging.
- **Device selection:** `--device` must be the wrapper device name
  `LLAMA_VM_GPU` (it appears in `llama-server --list-devices`). The physical
  GPU is chosen by the `LLAMA_VM_GPU` env var.

## Documentation

- [Experiment ladder](docs/experiment-ladder.md) — objectives, metrics, kill criteria
- [Architecture](docs/architecture.md) — detailed architecture and invariants
- [Building](BUILD.md) — ROCm build instructions
- [Testing](docs/testing.md) — unit tests, CLI tools, and model testing
- [Debugging](docs/debugging.md) — debugging notes and known issues
- [Patches](patches/README.md) — llama.cpp patches

## License

MIT — see [LICENSE](LICENSE).
