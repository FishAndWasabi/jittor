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

// Rewrite j-side fail-condition reads (`@x(j, expr)`) into shared-memory
// indexing (`s_x[((index_t)j-col_base)*xstride0+(expr)*xstride1]`) so the
// shared-memory mask kernel variant can evaluate the condition without
// replaying global loads for the column tile. i-side reads keep `@x(i, ...)`
// and stay in global memory (one row box per thread, cached in registers).
static string rewrite_fail_cond_for_shared(const string& cond) {
    const string pat = "@x(j,";
    string out;
    size_t pos = 0;
    while (pos < cond.size()) {
        size_t f = cond.find(pat, pos);
        if (f == string::npos) {
            out += cond.substr(pos);
            break;
        }
        out += cond.substr(pos, f - pos);
        // scan to the matching close paren (inner exprs may nest parens)
        size_t p = f + pat.size();
        size_t depth = 1;
        size_t q = p;
        while (q < cond.size() && depth > 0) {
            if (cond[q] == '(') depth++;
            else if (cond[q] == ')') depth--;
            q++;
        }
        if (depth != 0) {  // malformed: leave the rest untouched
            out += cond.substr(f);
            break;
        }
        string expr = cond.substr(p, q - p - 1);
        out += "s_x[((index_t)j-col_base)*xstride0+(" + expr + ")*xstride1]";
        pos = q;
    }
    return out;
}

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
    jk << "«FUNC_S:" << rewrite_fail_cond_for_shared(fail_cond);
    jk << "«XDIM=" << JK::hex1(x->shape.size());
    // 密度统计支持：仅当输入为 [n, >=4]（NMS box 布局）时编译统计代码
    jk << "«DENSITY=" << (x->shape.size() == 2 && x->shape[1] >= 4 ? 1 : 0);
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
        index_t start = 0;
        if (row_start == col_start) start = threadIdx.x + 1;  // 对角块从 i+1 起，免分支
        for (index_t k = start; k < col_size; k++) {
            const index_t j = col_base + k;
            if (@FUNC) t |= 1ULL << k;
        }
    }
    maskp[(size_t)i * nwords + col_start] = t;
}

// float 原子 min/max（CAS 循环）
__device__ __forceinline__ float atomicMinFloat(float* addr, float val) {
    int* addr_i = (int*)addr;
    int old = *addr_i, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(fminf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}
__device__ __forceinline__ float atomicMaxFloat(float* addr, float val) {
    int* addr_i = (int*)addr;
    int old = *addr_i, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}

// Shared-memory variant of the mask kernel (torchvision-style tiling): each
// block stages its 64-column tile into dynamic shared memory once, then every
// row thread evaluates the fail condition against that L1-speed buffer instead
// of replaying up to 64x the global loads of the plain variant.
// When DENSITY=1 (NMS box layout), col_start==0 blocks additionally reduce
// box-area/bbox stats into the stats buffer (5 floats: sum_area,minx,maxx,
// miny,maxy) for the adaptive gather dispatch.
__global__ static void candidate_mask_kernel_shm(
    @for(i, 0, XDIM, 1, index_t xshape@i, )
    Tx* __restrict__  xp,
    unsigned long long* __restrict__ maskp,
    int nwords
#if DENSITY
    , float* __restrict__ statsp
#endif
) {
    extern __shared__ Tx s_x[];

    // define cond stride
    index_t xstride@{XDIM-1} = 1;
    @for(i, XDIM-2, -1, -1, auto xstride@i = xstride@{i+1} * xshape@{i+1};)

    const index_t row_start = blockIdx.y;
    const index_t col_start = blockIdx.x;

#if DENSITY
    if (col_start == 0) {
        // 统计路径：负责 row_start 行的框（布局 x1,y1,x2,y2 在 dim 0..3）
        const index_t row_size = min(xshape0 - row_start * 64, (index_t)64);
        __shared__ float s_sum[64], s_minx[64], s_maxx[64], s_miny[64], s_maxy[64];
        float sum = 0.f, minx = 1e30f, maxx = -1e30f, miny = 1e30f, maxy = -1e30f;
        if (threadIdx.x < row_size) {
            const Tx* b = xp + (row_start * 64 + threadIdx.x) * xstride0;
            sum = (float)((b[2*xstride1] - b[0]) * (b[3*xstride1] - b[xstride1]));
            minx = (float)b[0]; maxx = (float)b[2*xstride1];
            miny = (float)b[xstride1]; maxy = (float)b[3*xstride1];
        }
        s_sum[threadIdx.x] = sum; s_minx[threadIdx.x] = minx;
        s_maxx[threadIdx.x] = maxx; s_miny[threadIdx.x] = miny; s_maxy[threadIdx.x] = maxy;
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (threadIdx.x < s && threadIdx.x + s < row_size) {
                s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
                s_minx[threadIdx.x] = fminf(s_minx[threadIdx.x], s_minx[threadIdx.x + s]);
                s_maxx[threadIdx.x] = fmaxf(s_maxx[threadIdx.x], s_maxx[threadIdx.x + s]);
                s_miny[threadIdx.x] = fminf(s_miny[threadIdx.x], s_miny[threadIdx.x + s]);
                s_maxy[threadIdx.x] = fmaxf(s_maxy[threadIdx.x], s_maxy[threadIdx.x + s]);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            atomicAdd(&statsp[0], s_sum[0]);
            atomicMinFloat(&statsp[1], s_minx[0]);
            atomicMaxFloat(&statsp[2], s_maxx[0]);
            atomicMinFloat(&statsp[3], s_miny[0]);
            atomicMaxFloat(&statsp[4], s_maxy[0]);
        }
        if (row_start > 0) return;  // 下对角块只做统计
        // row_start == 0：继续做对角块的 mask 计算
    }
#endif

    if (col_start < row_start) return;  // strictly below diagonal: no work

    const index_t col_base = col_start * 64;
    index_t col_size = xshape0 - col_base;
    if (col_size > 64) col_size = 64;

    // cooperative stage-in of the column tile
    const index_t tile_elems = col_size * xstride0;
    for (index_t k = threadIdx.x; k < tile_elems; k += 64)
        s_x[k] = xp[col_base * xstride0 + k];
    __syncthreads();

    const index_t i = row_start * 64 + threadIdx.x;
    if (i >= xshape0) return;
    unsigned long long t = 0;
    index_t start = 0;
    if (row_start == col_start) start = threadIdx.x + 1;  // 对角块从 i+1 起，免分支
    for (index_t k = start; k < col_size; k++) {
        const index_t j = col_base + k;
        if (@FUNC_S) t |= 1ULL << k;
    }
    maskp[(size_t)i * nwords + col_start] = t;
}

__global__ static void candidate_gather_kernel(
    index_t n, int nwords,
    const unsigned long long* __restrict__ maskp,
    Ty* __restrict__ yp,
    int* __restrict__ np
) {
    // dynamic shared: nwords x unsigned long long "removed" bitmask, kept in
    // L1-speed storage since every selection re-reads it (torchvision-style)
    extern __shared__ unsigned long long s_remv[];

    const int tid = threadIdx.x;
    const int tnum = blockDim.x;
    __shared__ index_t cur;
    __shared__ int n_sel;
    if (tid == 0) n_sel = 0;
    for (int w = tid; w < nwords; w += tnum) s_remv[w] = 0;
    __syncthreads();
    index_t i = 0;  // scan position, only thread 0 uses it
    while (1) {
        if (tid == 0) {
            index_t next = -1;
            while (i < n) {
                unsigned long long r = s_remv[i >> 6] >> (i & 63);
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
            s_remv[w] |= row[w];
        __syncthreads();
    }
    if (tid == 0) np[0] = n_sel;
}

// Single-sync gather variant (torchvision-style skeleton + __ffsll):
// every thread redundantly scans the current removed word in registers and
// jumps to the next unsuppressed bit with __ffsll, so the selection result is
// already known to all threads — the broadcast barrier of the thread-0-exclusive
// variant is eliminated, leaving one __syncthreads per selection.
__global__ static void candidate_gather_kernel_single_sync(
    index_t n, int nwords,
    const unsigned long long* __restrict__ maskp,
    Ty* __restrict__ yp,
    int* __restrict__ np
) {
    extern __shared__ unsigned long long s_remv[];
    const int tid = threadIdx.x;
    const int tnum = blockDim.x;
    __shared__ int n_sel;
    if (tid == 0) n_sel = 0;
    for (int w = tid; w < nwords; w += tnum) s_remv[w] = 0;
    __syncthreads();

    for (int nblock = 0; nblock < nwords; nblock++) {
        unsigned long long removed_val = s_remv[nblock];
        __syncthreads();
        while (removed_val != ~0ULL) {  // 当前 word 还有未抑制位
            const int pos = __ffsll(~removed_val) - 1;  // 寄存器内跳位
            removed_val |= 1ULL << pos;                 // 本地标记已处理
            const index_t c = (index_t)nblock * 64 + pos;
            if (c >= n) break;
            if (tid == 0) {
                yp[n_sel] = (Ty)c;
                n_sel++;
                s_remv[nblock] |= 1ULL << pos;  // shared 同步标记，防重选
            }
            const unsigned long long* row = maskp + (size_t)c * nwords;
            for (int w = nblock + tid; w < nwords; w += tnum)
                s_remv[w] |= row[w];
            __syncthreads();
            removed_val = s_remv[nblock];  // OR 更新后重新载入
        }
    }
    if (tid == 0) np[0] = n_sel;
}

// Unroll-scan gather variant (torchvision-style skeleton + __ffsll-free
// straight-line AND stream): all threads redundantly walk every bit of the
// current removed word with #pragma unroll, one __syncthreads per selection.
// Preferred over the __ffsll variant when candidates are dense (keep > ~30%),
// where per-jump loop overhead accumulates faster than skipped bits save.
__global__ static void candidate_gather_unroll_kernel(
    index_t n, int nwords,
    const unsigned long long* __restrict__ maskp,
    Ty* __restrict__ yp,
    int* __restrict__ np
) {
    extern __shared__ unsigned long long s_remv[];
    const int tid = threadIdx.x;
    const int tnum = blockDim.x;
    __shared__ int n_sel;
    if (tid == 0) n_sel = 0;
    for (int w = tid; w < nwords; w += tnum) s_remv[w] = 0;
    __syncthreads();

    for (int nblock = 0; nblock < nwords; nblock++) {
        unsigned long long removed_val = s_remv[nblock];
        __syncthreads();
        #pragma unroll
        for (int inblock = 0; inblock < 64; inblock++) {
            const index_t c = (index_t)nblock * 64 + inblock;
            if (c >= n) break;
            if (!(removed_val & (1ULL << inblock))) {
                if (tid == 0) { yp[n_sel] = (Ty)c; n_sel++; }
                const unsigned long long* row = maskp + (size_t)c * nwords;
                for (int w = nblock + tid; w < nwords; w += tnum)
                    s_remv[w] |= row[w];
                __syncthreads();
                removed_val = s_remv[nblock];
            }
        }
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
        size_t n_allocation, mask_allocation;
        int* np = (int*)exe.temp_allocator->alloc(4, n_allocation);
        size_t mask_size = (size_t)xshape0 * nwords * sizeof(unsigned long long);
        auto* maskp = (unsigned long long*)exe.temp_allocator->alloc(mask_size, mask_allocation);

        // elements per box (product of all dims except the first)
        index_t box_elems = 1;
        @for(i, 1, XDIM, 1, box_elems *= xshape@i;)

#if DENSITY
        // 密度统计缓冲：sum_area, minx, maxx, miny, maxy
        size_t stats_allocation;
        float* statsp = (float*)exe.temp_allocator->alloc(5 * sizeof(float), stats_allocation);
        float h_stats[5] = {0.f, 1e30f, -1e30f, 1e30f, -1e30f};
        checkCudaErrors(cudaMemcpyAsync(statsp, h_stats, 5 * sizeof(float), cudaMemcpyHostToDevice));
#endif

        dim3 grid(nwords, nwords);
        // Stage the 64-column tile in shared memory when it fits (48KB max
        // shared per block); otherwise fall back to the global-memory variant.
        const size_t tile_bytes = (size_t)box_elems * 64 * sizeof(Tx);
        if (tile_bytes <= 48 * 1024) {
            candidate_mask_kernel_shm<<<grid, 64, tile_bytes>>>(
                @for(i, 0, XDIM, 1, xshape@i, )
                xp,
                maskp,
                nwords
#if DENSITY
                , statsp
#endif
            );
        } else {
            candidate_mask_kernel<<<grid, 64>>>(
                @for(i, 0, XDIM, 1, xshape@i, )
                xp,
                maskp,
                nwords
            );
        }

#if DENSITY
        // 单次小 D2H，依据密度选择 gather 策略（keep≈0.3 ↔ density≈18）
        checkCudaErrors(cudaMemcpy(h_stats, statsp, 5 * sizeof(float), cudaMemcpyDeviceToHost));
        float mean_area = h_stats[0] / (float)xshape0;
        float field_area = std::max((h_stats[2] - h_stats[1]) * (h_stats[4] - h_stats[3]), 1e-6f);
        float density = (float)xshape0 * mean_area / field_area;
        bool use_ffsll = density > 18.0f;  // 稀疏(keep>0.3)→unroll；密集→ffsll
#endif

        // one thread per mask word is enough; fewer threads make the
        // per-selection __syncthreads() much cheaper for small inputs
        int gthreads = std::min(1024, std::max(32, ((nwords + 31) / 32) * 32));
#if DENSITY
        if (use_ffsll) {
            candidate_gather_kernel_single_sync<<<1, gthreads, (size_t)nwords * sizeof(unsigned long long)>>>(
                xshape0, nwords, maskp, yp, np);
        } else {
            candidate_gather_unroll_kernel<<<1, gthreads, (size_t)nwords * sizeof(unsigned long long)>>>(
                xshape0, nwords, maskp, yp, np);
        }
#else
        candidate_gather_kernel_single_sync<<<1, gthreads, (size_t)nwords * sizeof(unsigned long long)>>>(
            xshape0, nwords, maskp, yp, np);
#endif

        checkCudaErrors(cudaMemcpy(&n, np, 4, cudaMemcpyDeviceToHost));
        exe.temp_allocator->free(maskp, mask_size, mask_allocation);
        exe.temp_allocator->free(np, 4, n_allocation);
#if DENSITY
        exe.temp_allocator->free(statsp, 5 * sizeof(float), stats_allocation);
#endif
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
    if ((double)nn * nwords * 8 <= 4e9) {  // NO-FALLBACK-CPU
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
