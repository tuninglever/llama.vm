# Llama Virtual Memory Manager (ROCm unified-memory experiment)

## Objective (the single objective)

Run GGUF models **much larger than available RAM+VRAM** through llama.cpp on
AMD ROCm unified-memory hardware (NVMe + RAM + VRAM), with the memory
footprint **dictated by the operator** (a VRAM window), and the **pager —
not the OS — managing what is resident**: LRU eviction across the RAM and
VRAM tiers, file-backed re-faults, and prefetch.

This is a research experiment, not a serving system. The objectives are the
rungs of [docs/experiment-ladder.md](docs/experiment-ladder.md): pager core
at scale, a real-model ladder (28 GB → 70–150 GB → terabyte extrapolation),
and paging-policy experiments (batch-aware prefetch, eviction policy, page
size). Each rung has a go/no-go metric and kill criterion; do not build
features the ladder does not call for.

Done means: `llama-server -m <model> -ot '.*=LLAMA_VM_GPU' <pager budget
flags>` runs a real forward pass with model size >> budget, without OOM, on
an ROCm iGPU. Every feature in this repo is judged against this.

llama.cpp's existing oversize-model support is the baseline, not the goal:
`--load-mode mmap` (OS page cache — no user control, no VRAM tier, no swap),
`--n-gpu-layers` (static per-layer split), `--cpu-moe`/`--n-cpu-moe`
(static MoE expert placement), `--fit` (one-shot load-time fitting).
llama.cpp has **no runtime weight paging**: no user budget, no
operator-controlled LRU, no swap. That gap is the project.

## Platform (fixed)

- **ROCm only.** One build tree (`GGML_HIP=ON`), one device family
  (`LLAMA_VM_GPU=hip|rocm`, default `hip`). No CUDA, MLX, or Vulkan
  backends; no backend-directory fallback. `cpu` is accepted only as an
  explicit test backend.
- **File mode only.** The pager is built from the GGUF (`LLAMA_VM_GGUF`);
  weights fault from the file into the VRAM window (`LLAMA_VM_VRAM`) at
  compute time. No capture mode, no host buffer, no swap on this path
  (weights are read-only). On an iGPU the window is host-writable (HMM) and
  no RAM tier is needed; on a discrete ROCm device the RAM tier (default:
  one window) stages copies.
- **Models:** GGUF MoE, IQ1/IQ2-class first. Dense terabyte models are out
  of scope (bandwidth floor).

## Status

The pager engine is complete and validated standalone (faults/LRU/swap/
prefetch, both tiers; sharded GGUF up to ~434 GB / 2573 tensors / 11 shards;
`test_pager`, `test_gguf`, `llama-vm bench|tiered`). The demand-paging GPU
weight buffer (`src/ggml_buffer_gpu.cpp`, buft `LLAMA_VM_GPU`) runs a model
**larger than the VRAM window** through llama.cpp, reliably and fast: with
batch compute (the wrapper faults a batch of ops' weights into the window
and computes the batch as one real graph), `llama-server` (HIP) ran a
28 GB Qwen3.6-27B Q8_0 through a 3 GiB window — a completion took 2.4 s,
pager stats faults=30760 / evicts=30153, and repeated runs complete
reproducibly. The fault phase is at the machine's memory-bandwidth floor:
the pager reads GGUF bytes straight into the window in one pass on iGPUs
(`vram.cpu_accessible`), tier copies and swap → RAM reads are one-pass, and
the background prefetch worker stages the next batch's weight tensors as
contiguous blocks. When the operator's window covers the model, the whole
model faults in once and re-faults drop to zero (28 G window: faults=7683,
12.8 t/s vs 2.3 t/s at the 3 GiB window).

The budgets are read by the buffer from the `LLAMA_VM_*` env vars
(`LLAMA_VM_RAM`, `LLAMA_VM_VRAM`, `LLAMA_VM_GGUF`). Note: the
`--llama-vm-*` CLI flags are **not** present in any llama.cpp build — passing
them fails with `error: invalid argument`; set the env vars instead. The
`/work/llama.cpp` clone carries the llama.vm patch (the type-66 stub,
`patches/apply-llama.cpp-patches.sh`). If the clone is updated, re-run the
apply script.

**The objective is not yet met at terabyte scale** — that is Rung 4 of the
experiment ladder, gated on Rungs 1–3. See
[docs/experiment-ladder.md](docs/experiment-ladder.md).

## Repository layout

See [Architecture](docs/architecture.md) for the complete repository layout
and detailed component descriptions.

Key directories:
- `src/` — pager engine, buffer backend, VRAM tier, GGUF backend
- `include/` — public API (`llama_vm.h`)
- `tests/` — ctest suite
- `tools/llama-vm.cpp` — CLI tool
- `patches/` — llama.cpp patches (type-66 stub)
- `docs/` — documentation, including the experiment ladder

## Architecture

See [docs/architecture.md](docs/architecture.md) for the complete
architecture, including page table, tiers, LRU eviction, swap, prefetch,
MoE expert slices, sharded GGUF, buffer backend, llama.cpp integration, and
capacity governor.

Key concepts:
- **Page table** maps virtual addresses (one entry per tensor) to pages
- **Tiers** are RAM and VRAM caches with LRU eviction
- **Swap** handles dirty page write-back (pager-engine primitive; the
  file-mode GPU path never dirties pages)
- **GPU weight buffer** (`LLAMA_VM_GPU`) demand-pages weights into a
  user-capped VRAM window, file mode only

## Invariants and API constraints (read before changing)
- `tensor_data(name, t)` requires the *entire tensor* to fit in tier `t` at once — the
  capacity check is enforced and throws a descriptive error otherwise.
- `pager` owns a **copy** of its `config`; callers may pass temporaries. Do not store
  references to caller-owned config in the impl (a dangling reference here broke the CLI).
- `arena` allocations are 4 KiB aligned and first-fit; page slices packed inside a single
  allocation (gather blocks) are only ever freed as a whole block (see eviction unit above).
- GGUF tensors are aligned in the file, so the virtual address space does **not** map 1:1
  onto file offsets — always translate via `page_info::file_offset` / `tensor_info`.
- A dirty page evicted from its last tier needs a swap file; clean pages fall back to
  the source file.

## Build and test

See [BUILD.md](BUILD.md) for the ROCm build instructions and
[docs/testing.md](docs/testing.md) for the full test suite and CLI tools.

Quick build:
```sh
# Apply patches
patches/apply-llama.cpp-patches.sh /path/to/llama.cpp

# Build llama.cpp (ROCm)
cd /path/to/llama.cpp && cmake -S . -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip --target ggml-hip -j

# Build llama.vm
cd /path/to/llama.vm
cmake -S . -B build -DLlamaVM_LLAMA_CPP_DIR=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run tests
ctest --test-dir build --output-on-failure
```

## Performance findings

On a 28 GB Qwen3.6-27B Q8_0 on a Radeon 890M APU (iGPU):
- **Window far below the model (3 GiB):** every forward pass re-reads the whole working set from the page cache. The fault phase is at the memory-bandwidth floor (~16 GiB/s).
- **Window covers the model (28 G):** the model faults in once; later passes hit the gather's fast path with zero re-faults.
- **The operator's budget is the lever.** When the window covers the model, paging disappears; when it does not, the per-pass re-read at the memory-bandwidth floor is the cost.

## Conventions
- C++17, 4-space indent, snake_case members/functions
- No exceptions in hot paths; errors throw `std::runtime_error` from API boundaries
- No comments unless they explain *why*
- Keep tests deterministic and self-contained

## Next steps

The objectives are the [experiment ladder](docs/experiment-ladder.md).
In short: (1) re-roll the type-66 patch against current llama.cpp and
re-validate the 28 GB baseline end-to-end; (2) fix the O(pages) eviction
scans and benchmark the pager at 100k+ pages; (3) run the real-model ladder
(70–150 GB GGUF MoE) and record fault bytes/token; (4) batch-aware prefetch
and eviction-policy experiments; (5) terabyte extrapolation only if fault
bytes/token ≪ model size. Do not add CUDA/MLX, capture mode, host buffers,
ForthLLM, KV paging, or continuous batching — they are non-goals.

See [docs/debugging.md](docs/debugging.md) for debugging notes.
