# Debugging Notes

## A "stalled" llama-cli is usually the stdin-EOF prompt loop, not the GPU

After `--n-predict` is satisfied, llama-cli (without `--single-turn`) prints the `> ` prompt and reads stdin; with stdin at EOF (nohup/background runs) it busy-loops printing the prompt at ~40 MB/s (the process shows `R`, the output file grows by GBs, and the compute log is frozen at the last op — all of which looks exactly like a GPU hang).

Check `ls -l /proc/<pid>/fd/0` and the tail of the output file before suspecting the pager.

## Corrupted-data failures

Add temporary overlap checks over the page table (two pages with overlapping `[off, off+size)` in one tier) — the corruption that bit us was a freed shared arena block being reallocated, not a bad load.

## Swap counter monitoring

`stats` (`get_stats()`) exposes faults/evictions/swap counters; `test_gguf` prints them on success, which makes regressions (e.g. unexpected swap traffic) visible.

## After `git pull` in the llama.cpp clone, the type-66 patch can appear to "not fit"

`git apply` reports a context error when the upstream file has drifted. Re-roll
`patches/ggml-type66-kimi-q1-0-stub.patch` against the new upstream, re-run
`patches/apply-llama.cpp-patches.sh`, then rebuild the ggml libs + server in
`build-hip`.

## ROCm device indices

The wrapper's `LLAMA_VM_GPU=hipN` (and the VRAM window's device) select by the
ROCm runtime device order, which on a multi-GPU box can differ from
`rocm-smi`'s ordering. Verify the window landed on the intended device with a
`hipGetDeviceProperties` probe, not `rocm-smi` alone. On an iGPU, `rocm-smi`
may report a small VRAM total while ggml reports the full unified-memory
pool — that is expected (HMM), not a misconfiguration.

## Swap bugs found and fixed

One swap bug was found during a swap audit (commit `eba05a6`):

### Stale co-resident copy (silent corruption)
`dirty` is per-page, not per-tier, so a `write()` to a page resident in both
tiers left the other tier's copy stale. The gather fast path serves
tier-resident bytes without re-checking, so `tensor_data(..., vram)` would
return the pre-write bytes.

Fix: `pager::write()` now propagates the written bytes to the co-resident
copy.

## Eviction policy: LRU only

A per-decode-call "hot set" eviction bias was tried and reverted: in the wrapper's batch-compute path every tensor faulted during a decode call is "hot", so `evict_one` pass 0 found no victim and the no-swap guard aborted file-mode runs with the misleading "only dirty pages remain and no swap file is configured" (the pages are clean file-backed pages). LRU already keeps recently used pages at the MRU end, so the bias bought nothing.