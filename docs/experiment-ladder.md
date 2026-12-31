# Experiment Ladder — Objectives

This is the project's objective list. llama.vm is a **research experiment**,
not an inference server: an operator-budgeted, disk-backed, MoE-aware weight
pager for GGUF models on ROCm unified-memory hardware. Work proceeds up this
ladder; each rung has a go/no-go metric, and the ladder stops at the first
rung that fails its kill criterion.

## Platform (fixed)

- **Base platform:** NVMe disk + RAM + VRAM unified memory — an AMD ROCm
  iGPU (e.g. Radeon 890M, HMM). One build tree, one device family
  (`LLAMA_VM_GPU=hip|rocm`), no CUDA/MLX/Vulkan, no backend-directory
  fallback.
- **Path:** file mode only. The pager is built from the GGUF on NVMe
  (`LLAMA_VM_GGUF`); weights fault from the file into the VRAM window
  (`LLAMA_VM_VRAM`) at compute time. No capture mode, no host buffer, no
  swap on this path (weights are read-only).
- **Models:** GGUF MoE (IQ1/IQ2-class ultra-low-bit first). Dense models are
  out of scope: at the ~16 GiB/s fault floor a full-model pass is ~64 s/token
  at 1 TiB, so only sparse expert working sets can be viable.
- **Out of scope:** KV-cache paging, continuous batching, tensor parallelism,
  CUDA graphs, ForthLLM, production serving. vLLM/vllm-vpage owns those.

## Rung 0 — Reproducibility (done in the `rocm-unified` cleanup)

- [x] Tag the pre-cleanup tree (`pre-rocm-unified-cleanup`).
- [x] ROCm-only, file-mode-only integration layer; host buffer and ForthLLM
      removed from the build.
- [x] `T`/`P` suffixes in size parsing (`LLAMA_VM_RAM=1T` no longer parses to 0).
- [x] File-mode end-to-end test (`test_gpu_buffer`) writing its own synthetic
      GGUF and asserting faults/evictions through the wrapper.
- [ ] Re-roll `patches/ggml-type66-kimi-q1-0-stub.patch` against the current
      llama.cpp and rebuild `llama-server` with `GGML_HIP=ON`; verify
      `llama-server --list-devices` shows `LLAMA_VM_GPU` and a 28 GB model
      completes through a 3 GiB window.

## Rung 1 — Pager core at scale (no terabyte model needed)

Synthetic page tables of 100k–300k pages (1 TiB at 4 MiB pages is 262,144).

- [ ] Measure eviction time vs. page count; replace the O(pages) scans in
      `evict_one` / `evict_redundant` / gather cleanup with a block → resident
      pages index.
- [ ] Benchmark fault throughput (file → window, one pass) on the iGPU and
      against the ~16 GiB/s floor; record bytes_file / faults for a full walk.
- [ ] **Go/no-go:** eviction cost must be flat in page count (indexed), and
      fault throughput within 2× of the bandwidth floor.

## Rung 2 — Real-model ladder

GGUF MoE models, windows 3 / 8 / 16 / 32 GiB, short-to-medium contexts.

- [ ] 28 GB Qwen3.6-27B Q8_0 (regression baseline; expect ~2.4 s/completion
      at a 3 GiB window).
- [ ] 70–150 GB GGUF MoE (e.g. GLM-5 UD-IQ2_XXS, DeepSeek-V4-Flash Q4).
- [ ] Record per run: tokens/sec, **fault bytes/token**, faults, evictions,
      prefetch hit rate, peak RAM.
- [ ] **Kill criterion:** if fault bytes/token approaches model size
      (working set ≈ whole model), stop — the model is being re-read every
      token and this is a demo, not a system.

## Rung 3 — Paging policy experiments

The transferable output of the project. Compare on the Rung 2 models:

- [ ] Batch/graph-aware prefetch (next layer's experts from the graph) vs.
      the current page-order heuristic.
- [ ] Eviction: LRU (baseline) vs. clock / LFU / expert-affinity.
- [ ] Page-size sweep: 1 MiB / 4 MiB / 16 MiB (expert false-sharing vs.
      fault granularity).
- [ ] **Go/no-go:** a policy must cut fault bytes/token or raise tokens/sec
      by ≥ 2× over the LRU + page-order baseline on at least one MoE model.

## Rung 4 — Terabyte extrapolation

Only if Rung 3 shows fault bytes/token ≪ model size for MoE, and only on
external fast NVMe (this machine has 414 GiB free — it cannot hold a 1 TiB
GGUF).

- [ ] Run a ≥ 1 TiB GGUF (or the largest available, e.g. Kimi-K3 UD-IQ1_M,
      ~649 GB) through a 16–32 GiB window; publish fault bytes/token and
      tokens/sec.
- [ ] **Kill criterion:** if tokens/sec < 0.5 or the run requires more than
      one full-model fault per token, declare the TB goal a demonstration
      only and stop here.

## Success criteria

- A documented, reproducible ROCm-iGPU file-mode run of a model larger than
  RAM + window, with measured fault bytes/token.
- At least one paging policy that beats LRU + page-order prefetch by ≥ 2×.
- All of the above with the ctest suite green (no vacuous skips on the
  file-mode path).

## Non-goals (do not re-add without a ladder rung)

CUDA / MLX / Vulkan backends · capture mode · `LLAMA_VM` host buffer ·
ForthLLM · KV paging · continuous batching · tensor parallelism ·
`--llama-vm-*` CLI flags until the env-var path is proven at Rung 2.
