// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alfred Leung

#pragma once

// llama.vm GPU weight buffer (LLAMA_VM_GPU), file mode only.
//
// The buffer's base address is the pager's VRAM window (LLAMA_VM_VRAM) on the
// ROCm device (LLAMA_VM_GPU=hip|rocm, default hip). The pager is built from
// the model GGUF (LLAMA_VM_GGUF); the loader's writes are ignored and weights
// fault straight from the file into the window at compute time. The wrapper
// backend batches graph ops by which weight tensors fit the window.
//
// This is the ROCm unified-memory (NVMe + RAM + VRAM) path: on an iGPU the
// window is host-writable (HMM), so faults read the file straight into the
// window with no RAM tier; on a discrete ROCm device the RAM tier (default:
// one window) stages copies. "cpu" is accepted only as an explicit test
// backend (inner compute on a host buffer), never as a production fallback.

#include "llama_vm/llama_vm.h"

#include "ggml-backend.h"

namespace llama_vm {

    // the "LLAMA_VM_GPU" buffer type; safe to call repeatedly (returns the same object)
    ggml_backend_buffer_type_t ggml_gpu_buft();

    // the wrapper backend registry (compute device + memory-only device)
    ggml_backend_reg_t ggml_gpu_reg();

    // access the pager backing a LLAMA_VM_GPU buffer (nullptr otherwise);
    // the buffer owns the pager, so do not delete it
    const pager * gpu_buffer_pager(ggml_backend_buffer_t buffer);

} // namespace llama_vm

// C entry point for llama.cpp / external consumers
extern "C" {
    ggml_backend_reg_t llama_vm_ggml_gpu_reg(void);
}
