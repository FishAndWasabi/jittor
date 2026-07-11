// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "cudnn_wrapper.h"
#include "misc/cuda_flags.h"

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

struct cudnn_initer {

inline cudnn_initer() {
    if (!get_device_count()) return;
    checkCudaErrors(cudnnCreate(&cudnn_handle));
    LOGv << "cudnnCreate finished";
}

inline ~cudnn_initer() {
    if (!get_device_count()) return;
    checkCudaErrors(cudnnDestroy(cudnn_handle));
    LOGv << "cudnnDestroy finished";
}

} init;

} // jittor
