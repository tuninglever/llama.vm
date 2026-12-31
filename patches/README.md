# Patches

Patches for the llama.cpp tree, applied with:

```bash
patches/apply-llama.cpp-patches.sh /path/to/llama.cpp
```

| Patch | Purpose |
|---|---|
| `ggml-type66-kimi-q1-0-stub.patch` | ggml type 66 stub for UD-Q1_0 quantized models (e.g. Kimi-K3). Applied by the script. |

The ForthLLM KV-compaction patch and the MLX patches were removed with the
`rocm-unified` cleanup (ROCm unified-memory, file-mode only). They are
recoverable from the `pre-rocm-unified-cleanup` tag.
