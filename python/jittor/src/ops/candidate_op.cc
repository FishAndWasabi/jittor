// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "var.h"
#include "ops/candidate_op.h"
#ifdef JIT_cuda
#include "executor.h"
#endif

namespace jittor {

#ifndef JIT
CandidateOp::CandidateOp(Var* x, string&& fail_cond, NanoString dtype) : x(x), fail_cond(move(fail_cond)) {
    flags.set(NodeFlags::_cpu);
    flags.set(NodeFlags::_cuda);
    flags.set(NodeFlags::_manual_set_vnbb);
    y = create_output(nullptr, dtype);
}

void CandidateOp::infer_shape() {
    y->set_shape({-x->shape[0]});
}

void CandidateOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype();
    jk << "«Ty:" << y->dtype();
    jk << "«FUNC:" << fail_cond;
    jk << "«XDIM=" << JK::hex1(x->shape.size());
}

#else // JIT

#ifdef JIT_cuda

// Two-phase parallel candidate selection (torchvision-style bitmask NMS).
// Phase 1 computes the pairwise fail-condition matrix as a 64-bit bitmask
// with one block per 64x64 tile, using every SM of the GPU. Phase 2 resolves
// the sequential greedy dependency on a single block, but reads precomputed
// bitmask words instead of re-evaluating the condition, so its cost is
// O(n_selected * n/64) word operations instead of O(n^2) condition evaluations.

__global__ static void candidate_mask_kernel(
    @for(i, 0, XDIM, 1, index_t xshape@i, )
    Tx* __restrict__  xp,
    unsigned long long* __restrict__ maskp,
    int nwords
) {
    // define cond stride
    index_t xstride@{XDIM-1} = 1;
    @for(i, XDIM-2, -1, -1, auto xstride@i = xstride@{i+1} * xshape@{i+1};)

    const index_t row_start = blockIdx.y;
    const index_t col_start = blockIdx.x;
    const index_t i = row_start * 64 + threadIdx.x;
    if (i >= xshape0) return;
    unsigned long long t = 0;
    if (col_start >= row_start) {
        const index_t col_base = col_start * 64;
        index_t col_size = xshape0 - col_base;
        if (col_size > 64) col_size = 64;
        for (index_t k = 0; k < col_size; k++) {
            const index_t j = col_base + k;
            if (j <= i) continue;
            if (@FUNC) t |= 1ULL << k;
        }
    }
    maskp[(size_t)i * nwords + col_start] = t;
}

__global__ static void candidate_gather_kernel(
    index_t n, int nwords,
    const unsigned long long* __restrict__ maskp,
    unsigned long long* __restrict__ remvp,
    Ty* __restrict__ yp,
    int* __restrict__ np
) {
    const int tid = threadIdx.x;
    const int tnum = blockDim.x;
    __shared__ index_t cur;
    __shared__ int n_sel;
    if (tid == 0) n_sel = 0;
    for (int w = tid; w < nwords; w += tnum) remvp[w] = 0;
    __syncthreads();
    index_t i = 0;  // scan position, only thread 0 uses it
    while (1) {
        if (tid == 0) {
            index_t next = -1;
            while (i < n) {
                unsigned long long r = remvp[i >> 6] >> (i & 63);
                if (!(r & 1ULL)) { next = i; break; }
                unsigned long long nr = ~r;
                // skip over removed boxes a word at a time
                if (nr == 0) i = ((i >> 6) + 1) << 6;
                else i += __ffsll((long long)nr) - 1;
            }
            cur = next;
            if (next >= 0) {
                yp[n_sel] = (Ty)next;
                n_sel++;
                i = next + 1;
            }
        }
        __syncthreads();
        const index_t c = cur;
        if (c < 0) break;
        const unsigned long long* row = maskp + (size_t)c * nwords;
        for (int w = (int)(c >> 6) + tid; w < nwords; w += tnum)
            remvp[w] |= row[w];
        __syncthreads();
    }
    if (tid == 0) np[0] = n_sel;
}

// original single-block implementation; still the fastest choice for tiny
// inputs where the bitmask pass would only add a second kernel launch
__global__ static void candidate_serial_kernel(
    @for(i, 0, XDIM, 1, index_t xshape@i, )
    Tx* __restrict__  xp,
    Ty* __restrict__  yp,
    bool*  __restrict__  maskp,
    int* __restrict__ np
) {
    int n=0;
    int tid = threadIdx.x;
    int tnum = blockDim.x;

    // define cond stride
    index_t xstride@{XDIM-1} = 1;
    @for(i, XDIM-2, -1, -1, auto xstride@i = xstride@{i+1} * xshape@{i+1};)

    // generate d-for loop
    for (index_t i=0; i < xshape0; i++) {
        __syncthreads();
        if (!maskp[i]) continue;
        if (tid == 0) {
            yp[n] = i;
            n++;
        }
        for (index_t j=i+1+tid; j < xshape0; j+=tnum) {
            if (@FUNC) maskp[j] = 0;
        }
    }
    if (tid == 0) {
        np[0] = n;
    }
}

void CandidateOp::jit_run() {
    auto* __restrict__ xp = x->ptr<Tx>();
    // define cond shape
    @for(i, 0, XDIM, index_t xshape@i = x->shape[@i];)

    // define ys
    auto* __restrict__ yp = y->ptr<Ty>();
    int n = 0;
    if (xshape0 > 0 && xshape0 <= 512) {
        size_t n_allocation, bmask_allocation;
        int* np = (int*)exe.temp_allocator->alloc(4, n_allocation);
        bool* bmaskp = (bool*)exe.temp_allocator->alloc(xshape0, bmask_allocation);
        checkCudaErrors(cudaMemsetAsync(bmaskp, 1, xshape0));

        candidate_serial_kernel<<<1, (int)xshape0>>>(
            @for(i, 0, XDIM, 1, xshape@i, )
            xp,
            yp,
            bmaskp,
            np
        );
        checkCudaErrors(cudaMemcpy(&n, np, 4, cudaMemcpyDeviceToHost));
        exe.temp_allocator->free(bmaskp, xshape0, bmask_allocation);
        exe.temp_allocator->free(np, 4, n_allocation);
    } else if (xshape0 > 0) {
        const int nwords = (int)((xshape0 + 63) / 64);
        size_t n_allocation, mask_allocation, remv_allocation;
        int* np = (int*)exe.temp_allocator->alloc(4, n_allocation);
        size_t mask_size = (size_t)xshape0 * nwords * sizeof(unsigned long long);
        size_t remv_size = (size_t)nwords * sizeof(unsigned long long);
        auto* maskp = (unsigned long long*)exe.temp_allocator->alloc(mask_size, mask_allocation);
        auto* remvp = (unsigned long long*)exe.temp_allocator->alloc(remv_size, remv_allocation);

        dim3 grid(nwords, nwords);
        candidate_mask_kernel<<<grid, 64>>>(
            @for(i, 0, XDIM, 1, xshape@i, )
            xp,
            maskp,
            nwords
        );
        // one thread per mask word is enough; fewer threads make the
        // per-selection __syncthreads() much cheaper for small inputs
        int gthreads = std::min(1024, std::max(32, ((nwords + 31) / 32) * 32));
        candidate_gather_kernel<<<1, gthreads>>>(xshape0, nwords, maskp, remvp, yp, np);

        checkCudaErrors(cudaMemcpy(&n, np, 4, cudaMemcpyDeviceToHost));
        exe.temp_allocator->free(maskp, mask_size, mask_allocation);
        exe.temp_allocator->free(remvp, remv_size, remv_allocation);
        exe.temp_allocator->free(np, 4, n_allocation);
    }
    y->set_shape({n});
}
#else
void CandidateOp::jit_run() {
    using namespace std;
    auto* __restrict__ xp = x->ptr<Tx>();
    // define cond shape
    @for(i, 0, XDIM, index_t xshape@i = x->shape[@i];)
    // define cond stride
    index_t xstride@{XDIM-1} = 1;
    @for(i, XDIM-2, -1, -1, auto xstride@i = xstride@{i+1} * xshape@{i+1};)
    
    // define ys
    auto* __restrict__ yp = y->ptr<Ty>();
    int64 n=0;

    const index_t nn = xshape0;
    const int64 nwords = (nn + 63) / 64;
    // Two-phase bitmask path: the pairwise fail condition is precomputed in
    // parallel (OpenMP), then resolved by a word-level serial scan against
    // the selected-set bitmask. Same result as the serial loop below, since
    // suppression only ever comes from earlier (selected) boxes. Falls back
    // to the serial loop for small inputs or when the mask would be too big.
    if (nn > 512 && (double)nn * nwords * 8 <= 4e9) {
        typedef unsigned long long u64;
        u64* mask = new u64[(size_t)nn * nwords];
        // row = box i; bit j (j < i) = earlier box that would suppress i
        #pragma omp parallel for schedule(dynamic, 16)
        for (index_t i = 0; i < nn; i++) {
            u64* row = mask + (size_t)i * nwords;
            for (int64 w = 0; w <= (i >> 6); w++) row[w] = 0;
            for (index_t j = 0; j < i; j++) {
                if (@FUNC) row[j >> 6] |= 1ULL << (j & 63);
            }
        }
        u64* sel = new u64[nwords];
        for (int64 w = 0; w < nwords; w++) sel[w] = 0;
        for (index_t i = 0; i < nn; i++) {
            const u64* row = mask + (size_t)i * nwords;
            const int64 wmax = (i >> 6) + 1;
            bool pass = true;
            for (int64 w = 0; w < wmax; w++)
                if (row[w] & sel[w]) { pass = false; break; }
            if (pass) {
                yp[n] = i;
                n++;
                sel[i >> 6] |= 1ULL << (i & 63);
            }
        }
        delete[] mask;
        delete[] sel;
        y->set_shape({n});
        return;
    }

    // generate d-for loop
    for (index_t i=0; i < xshape0; i++) {
        bool pass = true;
        for (index_t j_=0; j_ < n; j_++) {
            index_t j = yp[j_];
            if (@FUNC) {
                pass = false;
                break;
            }
        }
        if (pass) {
            yp[n] = i;
            n++;
        }
    }
    y->set_shape({n});
}
#endif
#endif // JIT

} // jittor
