// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "cudnn_wrapper.h"
#include "misc/cuda_flags.h"
#include "misc/acl_graph_hooks.h"
#include "var.h"

namespace jittor {

cudnnHandle_t cudnn_handle;
// Per-(shape,dtype) conv algorithm cache. When it overflows, algo selection
// silently falls back to the cuDNN heuristic (slower) and stops caching, so a
// too-small limit degrades real multi-shape workloads (rect/multi-scale train,
// several models, and now fp16+fp32 which key separately). Each entry is a tiny
// string->enum pair, so a generous default costs negligible memory. Override
// with jt.cudnn.set_algorithm_cache_size(n).
int max_cache_size = 4096;
float max_workspace_ratio = 0.25;

void set_algorithm_cache_size(int size) {
    max_cache_size = size;
}

void set_max_workspace_ratio(float64 ratio) {
    max_workspace_ratio = ratio;
}

// ================= CUDA Graph capture/replay =================
// CUDA analogue of extern/acl/acl_graph.cc. Reuses the backend-neutral core
// hooks in misc/acl_graph_hooks.h (retained static pool + capture gate in the
// executor). Requires jittor built with `--default-stream per-thread` so that
// jittor's kernels and the cudnn handle both launch on cudaStreamPerThread,
// which is what we capture (the legacy NULL stream cannot be captured).
static cudaGraph_t cuda_graph_obj = nullptr;
static cudaGraphExec_t cuda_graph_exec = nullptr;
static Allocator* cuda_graph_pool = nullptr; // retained static pool (kept alive while a graph exists)
static void* cuda_graph_in_addr = nullptr;   // pinned input's fixed device address
static size_t cuda_graph_in_bytes = 0;

int cuda_graph_supported() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 10010
    return 1;
#else
    return 0;
#endif
}

void cuda_graph_set_streams() {
    // Route cudnn onto the per-thread stream so its work is captured alongside
    // jittor's own per-thread-compiled kernels.
    checkCudaErrors(cudnnSetStream(cudnn_handle, cudaStreamPerThread));
}

void cuda_graph_begin_pool() {
    // Redirect run_sync's allocations into a retained static pool so every Var
    // gets a fixed device address that survives into replay.
    cuda_graph_pool = acl_graph_make_pool(false);
    acl_graph_set_active_pool(cuda_graph_pool);
}

void cuda_graph_end_pool() {
    acl_graph_set_active_pool(nullptr);
    if (cuda_graph_pool) { acl_graph_free_pool(cuda_graph_pool); cuda_graph_pool = nullptr; }
}

void cuda_graph_capture_begin() {
    // executor.cc skips its end-of-run device sync while this is set (a sync
    // would break an in-progress stream capture).
    acl_graph_set_capturing(true);
    checkCudaErrors(cudaStreamBeginCapture(cudaStreamPerThread,
        cudaStreamCaptureModeThreadLocal));
}

int cuda_graph_capture_end() {
    cudaError_t st = cudaStreamEndCapture(cudaStreamPerThread, &cuda_graph_obj);
    acl_graph_set_capturing(false);
    // Stop routing allocations to the pool: subsequent eager forwards must use the
    // normal allocator, or they would reuse the graph's fixed addresses. The pool
    // stays retained (holds the graph's memory) until cuda_graph_end_pool().
    acl_graph_set_active_pool(nullptr);
    if (st != cudaSuccess || cuda_graph_obj == nullptr) {
        LOGw << "cuda_graph capture failed:" << cudaGetErrorString(st);
        return 0;
    }
    if (cuda_graph_exec) { cudaGraphExecDestroy(cuda_graph_exec); cuda_graph_exec = nullptr; }
    st = cudaGraphInstantiate(&cuda_graph_exec, cuda_graph_obj, nullptr, nullptr, 0);
    if (st != cudaSuccess) {
        LOGw << "cuda_graph instantiate failed:" << cudaGetErrorString(st);
        return 0;
    }
    return 1;
}

void cuda_graph_replay() {
    checkCudaErrors(cudaGraphLaunch(cuda_graph_exec, cudaStreamPerThread));
    checkCudaErrors(cudaStreamSynchronize(cudaStreamPerThread));
}

void cuda_graph_set_input_var(int64 var_ptr) {
    Var* v = (Var*)var_ptr;
    cuda_graph_in_addr = v->mem_ptr;
    cuda_graph_in_bytes = v->size;
}

void cuda_graph_set_input(int64 src_var_ptr) {
    // Copy fresh data into the graph's fixed input address (async on the same
    // per-thread stream, so the following replay is ordered after it).
    Var* v = (Var*)src_var_ptr;
    size_t n = (size_t)v->size < cuda_graph_in_bytes ? (size_t)v->size : cuda_graph_in_bytes;
    checkCudaErrors(cudaMemcpyAsync(cuda_graph_in_addr, v->mem_ptr, n,
        cudaMemcpyDeviceToDevice, cudaStreamPerThread));
}

struct cudnn_initer {

inline cudnn_initer() {
    if (!get_device_count()) return;
    checkCudaErrors(cudnnCreate(&cudnn_handle));
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    // per-thread build: keep cudnn on the same per-thread stream jittor's kernels
    // use, so normal execution has no cross-stream race and CUDA Graph can capture.
    checkCudaErrors(cudnnSetStream(cudnn_handle, cudaStreamPerThread));
#endif
    LOGv << "cudnnCreate finished";
}

inline ~cudnn_initer() {
    if (!get_device_count()) return;
    checkCudaErrors(cudnnDestroy(cudnn_handle));
    LOGv << "cudnnDestroy finished";
}

} init;

} // jittor
