# Testing

## Unit Tests

```sh
# Build
cmake -S . -B build -DLlamaVM_LLAMA_CPP_DIR=/path/to/llama.cpp
cmake --build build -j

# Run all tests
ctest --test-dir build --output-on-failure

# Individual tests
build/test_arena
build/test_pager
build/test_concurrent
build/test_gguf               # needs LLAMA_VM_TEST_MODEL=/path/to/model.gguf
build/test_vram               # needs LLAMA_VM_TEST_VRAM=1; cpu backend for tests
LLAMA_VM_TEST_VRAM=1 LLAMA_VM_VRAM_BACKEND=cpu build/test_vram
build/test_gpu_buffer         # GPU buffer + wrapper, file mode on a synthetic GGUF
                              # (inner compute backend: cpu, test-only)
```

`test_gpu_buffer` is the file-mode end-to-end proof: it writes a synthetic
GGUF, faults weights from disk through the wrapper, and verifies bit-exact
graph results, evictions, and MoE expert-slice residency. `test_gguf`
verifies every tensor of a real model through the pager and skips when no
model is available.

## CLI Tools

```sh
# Model info
build/llama-vm info   <model.gguf> [--ram 64M] [--vram 32M] [--page 4M] [--backend hip]

# Verify pages
build/llama-vm verify <model.gguf> [--ram 16M] [--vram 64M] [--tensor NAME]

# Benchmark
build/llama-vm bench  <model.gguf> [--ram 32M] [--vram 32M] [--backend hip] [--pattern seq|rand] [--pass N] [--swap FILE]

# Page table
build/llama-vm pages  <model.gguf> [--ram 64M] [--vram 32M] [--page 4M] [--backend hip]

# Capacity plan
build/llama-vm plan   <model.gguf> --ram AVAIL_RAM --vram AVAIL_VRAM

# Tiered test (exercise RAM + VRAM + file + tier copies, then verify every page)
build/llama-vm tiered <model.gguf> --ram 1G --vram 1G --backend hip

# Self-contained demo (no model needed)
build/llama-vm demo
```

`--backend cpu` runs the VRAM tier on a host buffer (useful without a GPU).
Size arguments accept `K`/`M`/`G`/`T`/`P` suffixes.

## Model Testing (ROCm)

Use the ladder in [experiment-ladder.md](experiment-ladder.md). The
regression baseline is a 28 GB Qwen3.6-27B Q8_0 through a 3 GiB window:

```bash
export LLAMA_VM_GPU=hip
export LLAMA_VM_VRAM=3G
export LLAMA_VM_GGUF=/path/to/model.gguf
llama-server -m /path/to/model.gguf --device LLAMA_VM_GPU -ot '.*=LLAMA_VM_GPU' \
             -ngl 99 --load-mode none --port 8123
```

Larger GGUF MoE models (70–150 GB, then ≥ 1 TiB on external NVMe) follow
the ladder's go/no-go metrics: tokens/sec, fault bytes/token, faults,
evictions, prefetch hit rate.

## Testing Notes

- **Use `--single-turn`** with llama-cli to avoid the stdin-EOF prompt loop.
- **VRAM window size** is the key parameter — smaller windows force more
  demand paging.
- **Performance expectation:** smaller windows will be slower due to more
  frequent page faults, but should still complete successfully.
- **Monitor pager stats** with `LLAMA_VM_DEBUG=1` to verify demand paging is
  working correctly.

## Troubleshooting

- If the model doesn't fit in the specified VRAM window, increase
  `LLAMA_VM_VRAM` (the window must cover the largest *plain* tensor).
- If you see "fatal error" messages, check that the ggml type 66 stub is
  built (for Kimi-K3 UD-Q1_0 models).
- If a model hangs, verify that `--single-turn` is used with llama-cli.
- Use `LLAMA_VM_DEBUG=1` to enable detailed logging for debugging.
