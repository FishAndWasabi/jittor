// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <cuda_runtime.h>
#include <cudnn.h>
#include <cuda_fp16.h>
#ifndef IS_ROCM
#include <cuda_bf16.h>
#endif
#include "utils/log.h"
#include "helper_cuda.h"
#include "fp16_emu.h"
#include "common.h"

namespace jittor {

EXTERN_LIB cudnnHandle_t cudnn_handle;
EXTERN_LIB int max_cache_size;
EXTERN_LIB float max_workspace_ratio;

// @pyjt(set_algorithm_cache_size)
void set_algorithm_cache_size(int size);

// @pyjt(set_max_workspace_ratio)
void set_max_workspace_ratio(float64 ratio);

// ---- CUDA Graph capture/replay (CUDA analogue of extern/acl/acl_graph.cc) ----
// Requires jittor compiled with `--default-stream per-thread` so kernels and the
// cudnn handle share one capturable stream (cudaStreamPerThread).
// @pyjt(cuda_graph_supported)
int cuda_graph_supported();
// @pyjt(cuda_graph_set_streams)
void cuda_graph_set_streams();
// @pyjt(cuda_graph_begin_pool)
void cuda_graph_begin_pool();
// @pyjt(cuda_graph_end_pool)
void cuda_graph_end_pool();
// @pyjt(cuda_graph_capture_begin)
void cuda_graph_capture_begin();
// @pyjt(cuda_graph_capture_end)
int cuda_graph_capture_end();
// @pyjt(cuda_graph_replay)
void cuda_graph_replay();
// record the pinned input device address (call after allocating it in the pool)
// @pyjt(cuda_graph_set_input_var)
void cuda_graph_set_input_var(int64 var_ptr);
// copy a fresh input into the pinned address, then replay
// @pyjt(cuda_graph_set_input)
void cuda_graph_set_input(int64 src_var_ptr);


template <typename T_ELEM> __inline__  cudnnDataType_t getDataType();
template <> __inline__ cudnnDataType_t getDataType<half1>() { return CUDNN_DATA_HALF;   }
template <> __inline__ cudnnDataType_t getDataType<float>() { return CUDNN_DATA_FLOAT;  }
#ifndef IS_ROCM
template <> __inline__ cudnnDataType_t getDataType<__nv_bfloat16>() { return CUDNN_DATA_BFLOAT16;  }
#endif

} // jittor
