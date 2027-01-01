# Reorganization Note — ROCm Unified-Memory, File-Mode Focus

Date: 2026-12-31
Branch: `rocm-unified` (commit `5ad9691`)
Baseline: annotated tag `pre-rocm-unified-cleanup` at `91fecdc` (the
previous `main` tip, preserved for rollback)

## What this reorganization was

A deliberate narrowing of scope before further development. The tree had
accumulated parallel efforts — CUDA/MLX/Vulkan backends, a host `LLAMA_VM`
buffer, a capture mode, and the ForthLLM KV-compaction feature — each of
which added session/build fallback complexity and none of which the
experiment's core question needed. This round removed them and committed
the project to a single, testable shape:

- **ROCm focused.** One build tree (`GGML_HIP=ON`), one device family
  (`LLAMA_VM_GPU=hip|rocm`, default `hip`). No CUDA, MLX, or Vulkan
  backends; no backend-directory fallback. `cpu` is accepted only as an
  explicit test backend.
- **File mode only.** The pager is built from the GGUF (`LLAMA_VM_GGUF`);
  weights fault from the file into the VRAM window (`LLAMA_VM_VRAM`) at
  compute time. No capture mode, no host buffer, no swap on this path
  (weights are read-only).
- **Single machine type.** Development and validation target one class of
  machine: a single AMD ROCm iGPU with unified memory (NVMe + RAM + VRAM,
  HMM — e.g. the Radeon 890M APU used for the 28 GB baseline). Discrete
  ROCm devices work through the RAM staging tier, but they are not a
  separate development track. Multi-GPU, tensor-parallel, and
  distributed setups are out of scope.

The pager engine itself (faults, LRU eviction, swap, prefetch, sharded GGUF,
MoE expert slices) is unchanged in behavior; only the integration layer
around it was cleaned up.

## What was removed

- ForthLLM (`src/forthllm.cpp`, `src/squeezer.cpp`, `src/jl_projector.cpp`,
  `src/bwt.cpp`, `src/fm_index.cpp`, headers, tests, docs, and its
  llama.cpp KV-compaction patch).
- Host `LLAMA_VM` buffer (`src/ggml_buffer.cpp`, `src/ggml_buffer.h`,
  `ggml-llamavm-cpu` shim) and capture mode (`attach_host_region` /
  `attach_captured_region` pager primitives).
- CUDA / MLX / Vulkan dispatch in `src/vram.cpp` and
  `src/ggml_buffer_gpu.cpp`, plus the `LLAMA_VM_BACKEND_DIR` fallback.
- MLX and xcframework patches; the patch script now applies only the
  ggml type-66 stub.

Everything removed is recoverable from the `pre-rocm-unified-cleanup` tag.

## What was kept / added

- The pager core and the `LLAMA_VM_GPU` demand-paging weight buffer
  (`src/ggml_buffer_gpu.cpp`), now file-mode only.
- `T`/`P` suffixes in size parsing (previously `1T` silently parsed to 0).
- `test_gpu_buffer` rewritten as a file-mode end-to-end test on a synthetic
  GGUF (whole-tensor faults, evictions, MoE expert-slice residency).
- `docs/experiment-ladder.md` — the project objectives, with go/no-go
  metrics and kill criteria per rung.

## Validation at reorganization time

Fresh configure against `/work/llama.cpp` (`GGML_HIP=ON` build):
`cmake --build build` clean, `ctest --test-dir build` **6/6 pass**,
including `test_vram` on the CPU test backend. `main` was not modified.

## Next steps

The objectives are the rungs of
[experiment-ladder.md](experiment-ladder.md):

1. **Rung 0 (finish):** re-roll `patches/ggml-type66-kimi-q1-0-stub.patch`
   against current llama.cpp, rebuild `llama-server` with `GGML_HIP=ON`,
   and re-validate the 28 GB Qwen3.6-27B Q8_0 baseline through a 3 GiB
   window.
2. **Rung 1:** fix the O(pages) eviction scans (block → resident-pages
   index) and benchmark the pager at 100k–300k synthetic pages.
3. **Rung 2:** real-model ladder — 28 GB regression, then 70–150 GB GGUF
   MoE at 3/8/16/32 GiB windows, recording fault bytes/token.
4. **Rung 3:** paging-policy experiments — batch/expert-aware prefetch,
   eviction policy, page-size sweep — against the LRU + page-order baseline.
5. **Rung 4:** terabyte extrapolation only if fault bytes/token ≪ model
   size, and only on external fast NVMe (this machine cannot hold a 1 TiB
   GGUF).

Do not re-add CUDA/MLX, capture mode, host buffers, ForthLLM, KV paging,
or continuous batching without a ladder rung calling for it.
