#!/usr/bin/env bash
# Apply the llama.vm llama.cpp patches to a llama.cpp source tree.
#
# Usage: patches/apply-llama.cpp-patches.sh [path-to-llama.cpp]
#
# Applies only the ggml type-66 stub (needed for UD-Q1_0 quantized models
# such as Kimi-K3). The ForthLLM KV-compaction patch was removed with the
# ForthLLM feature; it is recoverable from the pre-rocm-unified-cleanup tag.
# The patches are applied with `git apply` from the llama.cpp repo root, so
# the tree must be a git checkout (or at least have the files at the expected
# paths). Applying an already-applied patch is a no-op.
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-}"
for arg in "$@"; do
    case "${arg}" in
        -*) echo "usage: $0 [path-to-llama.cpp]" >&2; exit 1 ;;
        *) LLAMA_CPP_DIR="${arg}" ;;
    esac
done
[[ -n "${LLAMA_CPP_DIR}" ]] || { echo "usage: $0 [path-to-llama.cpp]" >&2; exit 1; }

cd "${LLAMA_CPP_DIR}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if git apply --check "${SCRIPT_DIR}/ggml-type66-kimi-q1-0-stub.patch" 2>/dev/null; then
    echo "applying ggml-type66-kimi-q1-0-stub.patch"
    git apply "${SCRIPT_DIR}/ggml-type66-kimi-q1-0-stub.patch"
elif git apply --reverse --check "${SCRIPT_DIR}/ggml-type66-kimi-q1-0-stub.patch" 2>/dev/null; then
    echo "skipping ggml-type66-kimi-q1-0-stub.patch (already applied)"
else
    echo "ERROR: ggml-type66-kimi-q1-0-stub.patch does not apply cleanly and is not already applied" >&2
    exit 1
fi

echo "llama.cpp patches applied. Rebuild the ggml libs in your build dir:"
echo "  cmake --build ${LLAMA_CPP_DIR}/<build-dir> --target ggml-base ggml -j"
