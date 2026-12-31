# Architecture

## Objective

Run GGUF models **much larger than available RAM + VRAM** through llama.cpp
on ROCm unified-memory hardware (NVMe + RAM + VRAM), with the memory
footprint **dictated by the operator** (a VRAM window), and the **pager —
not the OS — managing what is resident**: LRU eviction across the RAM and
VRAM tiers, file-backed re-faults, and prefetch. This is a research
experiment; the objectives and kill criteria are in
[experiment-ladder.md](experiment-ladder.md).

## Core Concepts

### Page Table
Every attached region (each GGUF tensor is one region) is split into
fixed-size pages (default 4 MiB). Pages are the unit of faulting, caching,
and eviction. `page_starts` maps virtual addresses to pages.

### Tiers
RAM and VRAM are independent caches, each backed by one aligned buffer and
an `arena` allocator that hands out per-page slices. A page may be resident
in both tiers; the most recently modified tier is authoritative, clean pages
fall back to the source file. VRAM is a ggml backend buffer on a ROCm/HIP
device. On an iGPU the window is host-writable (HMM), so the pager reads
source files straight into it in one pass; on a discrete device faults go
file → scratch → device.

### LRU + Smart Eviction
Each tier keeps an LRU list (MRU at front). When space is needed, the pager
evicts the least recently used victim, preferring victims that need no swap
write-back and deferring dirty last-copy pages to a second pass.

### Eviction Unit
A `tensor_data()` call gathers a whole tensor into **one** arena allocation
shared by its pages (this is what makes the returned pointer contiguous).
Consequently eviction and the gather free-loop operate on the whole block:
every resident page in the block is detached, and each dirty last-copy page
in the block is written back to the swap file first. Pinned pages (or pinned
co-tenants in the same block) are never evicted.

### Swap
Optional swap file, one slot per page. Only dirty pages whose last copy is
being evicted are written back; re-faults prefer the swap slot over the
source file. Swap is crash-recoverable via a validity bitmap and
`fdatasync`. The ROCm file-mode path never dirties pages (weights are
read-only), so swap is a pager-engine primitive for `write()` users, not a
feature of the GPU path.

### Safe Access
- `read()`/`write()` copy through the pager and are never invalidated by
  eviction
- `resolve_page()`/`tensor_data()` return direct pointers that stay valid
  only until the page is evicted by a later operation

### Prefetch
Optional background worker (`cfg.prefetch`) that faults in the next
sequential page on a fault, plus explicit work: `prefetch_range()` enqueues
a page range and `prefetch_tensor()` enqueues a whole tensor, staged as one
contiguous arena block so a later `tensor_data()` finds the pages already
contiguous and reuses the block without copying. The GPU wrapper stages the
next batch's tensors this way, in virtual-address order (batch-aware
prefetch is a Rung 3 experiment).

### MoE Expert Slices
`tensor_data_range` faults only the pages covering a byte sub-range of a
tensor, so a huge MoE expert tensor is paged per-expert (per view) rather
than pulled in whole.

### Sharded GGUF
`from_gguf` handles split models (the `gguf.split.count` / `gguf.split_no`
keys). The first split holds the full metadata plus its own tensors; every
other split lists only the tensors it stores, with offsets relative to its
own data section. `from_gguf` requires the first split, derives the sibling
paths, and attaches each shard's tensors backed by that shard's file.

## Buffer Backend

### GPU Weight Buffer (`LLAMA_VM_GPU`)
A non-host `buffer_type` whose base is the pager's VRAM tier — a user-capped
**window** (`LLAMA_VM_VRAM`, required), not the whole model. File mode
only: the pager is built from the GGUF file (`LLAMA_VM_GGUF`), the loader's
writes are ignored, and weights fault straight from the file into the window
at compute time. The RAM tier (default: one window) stages copies only on
discrete devices; on an iGPU the window is host-writable and no RAM tier is
needed.

**Wrapper backend:** Intercepts `graph_compute` and splits the graph into
**batches**: the longest run of consecutive ops whose unique weight tensors
can be resident in the window at once. For each batch, it faults those
weights in (`tensor_data`, pinning each), re-points `tensor->data` at the
contiguous window blocks, computes the batch as one real graph on the inner
ROCm backend, and synchronizes once.

**Inner compute backend:** ROCm/HIP only, chosen by `LLAMA_VM_GPU=hip|rocm`
(default `hip`), optionally with a device index (`hip1` = second ROCm
device). `cpu` is accepted only as an explicit test backend. There is no
backend-directory fallback: llama.cpp must be built with `GGML_HIP=ON`.

## llama.cpp Integration

Weights are routed to the buffer via `llama_model_params.tensor_buft_overrides`
(a `{regex, buft}` list; our buft is used verbatim, bypassing the
`supports_op` gate). A memory-only device (`LLAMA_VM_GPU_MEM`) exists so
llama.cpp's `-ot` parser can resolve the name `LLAMA_VM_GPU` to the buft; it
is never used for compute.

**Important:** Load with `LLAMA_LOAD_MODE_NONE`. With mmap, the loader swaps
a host `buffer_type` for the stock CPU buft, which would silently disable
demand paging.

## Capacity Governor

`plan_capacity(model_size, avail_ram, avail_vram)` sizes the tiers from a
model: RAM is filled first, then VRAM with the model's remainder; the total
is capped at the capacity the model needs (the arena rounds each page's
slice up to 4 KiB). `fits` reports whether the whole model can be cached.
The GPU buffer does not use it: budgets come from the `LLAMA_VM_*` env vars.

## Invariants and API Constraints

- `tensor_data(name, t)` requires the **entire tensor** to fit in tier `t` at once
- `pager` owns a **copy** of its `config`; callers may pass temporaries
- `arena` allocations are 4 KiB aligned and first-fit; page slices packed
  inside a single allocation are only ever freed as a whole block
- GGUF tensors are aligned in the file, so the virtual address space does
  **not** map 1:1 onto file offsets — always translate via
  `page_info::file_offset` / `tensor_info`
- A dirty page evicted from its last tier needs a swap file; clean pages
  fall back to the source file

## Repository Layout

```
include/llama_vm/llama_vm.h   public API (config, pager, tensor_info, page_info, stats,
                                plan_capacity)
src/arena.h                   per-tier fixed-size allocator (first-fit, 4 KiB aligned)
src/pager-impl.h              pager internals (page table, LRU lists, prefetch, swap bitmap)
src/pager.cpp                 paging engine: faults, eviction, swap (crash-recoverable),
                                read/write, prefetch
src/vram.{h,cpp}              VRAM tier backend (ggml buffer; ROCm/HIP, cpu test-only)
src/gguf.cpp                  GGUF backend: tensors -> regions (single-file + sharded/split)
src/ggml_buffer_gpu.{h,cpp}   GPU weight buffer (LLAMA_VM_GPU) + wrapper compute backend
src/ggml_backend_gpu_shim.cpp dlopen shim -> libggml-llamavm-gpu.so (wrapper backend)
src/vm_env.h                  K/M/G/T/P size parsing + env-var size helpers (budgets)
tests/                        test_arena, test_pager, test_concurrent, test_gguf,
                                test_vram, test_gpu_buffer (ctest)
tools/llama-vm.cpp            CLI: info / verify / bench / pages / plan / tiered / demo
patches/                      llama.cpp patches (type-66 stub)
docs/                         documentation, incl. experiment-ladder.md (objectives)
```
