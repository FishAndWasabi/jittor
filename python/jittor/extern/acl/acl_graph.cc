// ***************************************************************
// ACLGraph (aclmdlRICapture) integration for Jittor's Ascend backend.
// Phase B: self-test validating the static SFRL pool + dedicated retained
// workspace + capture/replay + workspace-isolation, entirely in the fast ACL
// module (no core recompile). Bundle/hook logic added in Phase D.
// ***************************************************************
#include "common.h"
#include <acl/acl.h>
#include "acl/acl_mdl.h"
#include "aclnnop/aclnn_mul.h"
#include "misc/acl_graph_hooks.h"
#include "var.h"
#include <sys/time.h>
#include <vector>

// NOTE on architecture: this file compiles into the FAST ACL module, which is
// dlopen'd separately from jittor_core. Core is loaded RTLD_GLOBAL|RTLD_DEEPBIND,
// but the SFRLAllocator vtable (_ZTVN6jittor13SFRLAllocatorE) is NOT resolvable
// here, so `new SFRLAllocator` must NOT live in this module — the static pool is
// constructed core-side (extra_core_files) in Phase C/D. This module only holds
// vtable-free capture/replay mechanics + the @pyjt surface.

namespace jittor {

extern aclrtStream aclstream;
extern void* workspaceAddr;
extern uint64_t nowWorkSpaceSize;
extern bool acl_graph_freeze_workspace;

static double now_ms() {
    struct timeval t; gettimeofday(&t, 0);
    return t.tv_sec * 1000.0 + t.tv_usec / 1000.0;
}

bool acl_graph_supported() {
    // capture symbols are linked from libascendcl (Phase A dlsym confirmed
    // they resolve on this driver); Phase D adds the runtime dlsym guard.
    return true;
}

// Module-side self-test: validates capture/replay + dedicated retained workspace
// + R2 workspace-isolation through the @pyjt surface, using aclrtMalloc'd fixed
// buffers (the PoC's proven mechanism). The SFRL static-pool path is validated
// core-side in Phase C. Returns 1 on full pass, 0 on correctness fail, <0 on
// capture error.
int acl_graph_selftest() {
    const int NUM_OPS = 200, ITERS = 50;
    const int64_t N = 8LL * 64 * 80 * 80;
    const size_t bytes = N * sizeof(float);

    void *pa, *pb, *po;
    aclrtMalloc(&pa, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&pb, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&po, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    int64_t shp[1] = { N }, strd[1] = { 1 };
    auto ta = aclCreateTensor(shp,1,ACL_FLOAT,strd,0,ACL_FORMAT_ND,shp,1,pa);
    auto tb = aclCreateTensor(shp,1,ACL_FLOAT,strd,0,ACL_FORMAT_ND,shp,1,pb);
    auto to = aclCreateTensor(shp,1,ACL_FLOAT,strd,0,ACL_FORMAT_ND,shp,1,po);

    uint64_t ws = 0; aclOpExecutor* ex0 = nullptr;
    aclnnMulGetWorkspaceSize(ta, tb, to, &ws, &ex0);
    size_t wsz = ws > 0 ? ws : 16;
    void* wsbuf; aclrtMalloc(&wsbuf, wsz, ACL_MEM_MALLOC_HUGE_FIRST);

    // eager: full GetWorkspaceSize + execute per op
    for (int w=0; w<3; w++) {
        for (int i=0;i<NUM_OPS;i++){ uint64_t w2; aclOpExecutor* e;
            aclnnMulGetWorkspaceSize(ta,tb,to,&w2,&e); aclnnMul(wsbuf,w2,e,aclstream);}
        aclrtSynchronizeStream(aclstream);
    }
    double t0 = now_ms();
    for (int it=0; it<ITERS; it++) {
        for (int i=0;i<NUM_OPS;i++){ uint64_t w2; aclOpExecutor* e;
            aclnnMulGetWorkspaceSize(ta,tb,to,&w2,&e); aclnnMul(wsbuf,w2,e,aclstream);}
        aclrtSynchronizeStream(aclstream);
    }
    double eager = (now_ms()-t0)/ITERS;

    // capture into a replayable model
    aclmdlRI model = nullptr;
    aclmdlRICaptureBegin(aclstream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL);
    for (int i=0;i<NUM_OPS;i++){ uint64_t w2; aclOpExecutor* e;
        aclnnMulGetWorkspaceSize(ta,tb,to,&w2,&e); aclnnMul(wsbuf,w2,e,aclstream);}
    aclmdlRICaptureEnd(aclstream, &model);
    if (!model) { LOGir << "SELFTEST capture FAILED"; return -1; }

    for (int w=0;w<3;w++){ aclmdlRIExecuteAsync(model,aclstream); aclrtSynchronizeStream(aclstream);}
    double t1 = now_ms();
    for (int it=0; it<ITERS; it++){ aclmdlRIExecuteAsync(model,aclstream); aclrtSynchronizeStream(aclstream);}
    double replay = (now_ms()-t1)/ITERS;

    // correctness: chain out=a*b with a=1 => out==b. set a=1,b=3 -> 3
    float ha[16],hb[16],hc[16]; for(int i=0;i<16;i++){ha[i]=1;hb[i]=3;}
    aclrtMemcpy(pa,64,ha,64,ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(pb,64,hb,64,ACL_MEMCPY_HOST_TO_DEVICE);
    aclmdlRIExecuteAsync(model,aclstream); aclrtSynchronizeStream(aclstream);
    aclrtMemcpy(hc,64,po,64,ACL_MEMCPY_DEVICE_TO_HOST);
    bool correct = (hc[0]==3.0f);

    // R2 (workspace-UAF isolation): allocate a big buffer AFTER capture (simulating
    // the global workspace growing/realloc). Because the captured ops use the
    // DEDICATED wsbuf, replay must stay correct. set b=5 -> out==5.
    void* big; aclrtMalloc(&big, wsz*4+(1<<20), ACL_MEM_MALLOC_HUGE_FIRST);
    for(int i=0;i<16;i++) hb[i]=5;
    aclrtMemcpy(pb,64,hb,64,ACL_MEMCPY_HOST_TO_DEVICE);
    aclmdlRIExecuteAsync(model,aclstream); aclrtSynchronizeStream(aclstream);
    aclrtMemcpy(hc,64,po,64,ACL_MEMCPY_DEVICE_TO_HOST);
    bool r2 = (hc[0]==5.0f);

    LOGir << "SELFTEST eager_ms=" << eager << " replay_ms=" << replay
          << " speedup=" << eager/replay << " correct=" << correct
          << " r2_ws_isolated=" << r2;

    aclmdlRIDestroy(model);
    aclDestroyTensor(ta); aclDestroyTensor(tb); aclDestroyTensor(to);
    aclrtFree(wsbuf); aclrtFree(big); aclrtFree(pa); aclrtFree(pb); aclrtFree(po);
    return (correct && r2) ? 1 : 0;
}

// Phase C validation: same capture/replay, but buffers come from the CORE-side
// static-pool factory acl_graph_make_pool() and are used through the base
// Allocator* interface (virtual dispatch resolves to core's SFRLAllocator). Also
// checks pool RETENTION: earlier addresses stay fixed after further allocs.
// Returns 1 on full pass, 0 on correctness/retention fail, <0 on capture error.
int acl_graph_selftest_pool() {
    const int NUM_OPS = 200, ITERS = 50;
    const int64_t N = 8LL * 64 * 80 * 80;
    const size_t bytes = N * sizeof(float);

    Allocator* pool = acl_graph_make_pool(false);   // core factory (vtable in core)
    size_t aa, ab, ao;
    void* pa = pool->alloc(bytes, aa);
    void* pb = pool->alloc(bytes, ab);
    void* po = pool->alloc(bytes, ao);

    int64_t shp[1] = { N }, strd[1] = { 1 };
    auto ta = aclCreateTensor(shp,1,ACL_FLOAT,strd,0,ACL_FORMAT_ND,shp,1,pa);
    auto tb = aclCreateTensor(shp,1,ACL_FLOAT,strd,0,ACL_FORMAT_ND,shp,1,pb);
    auto to = aclCreateTensor(shp,1,ACL_FLOAT,strd,0,ACL_FORMAT_ND,shp,1,po);

    uint64_t ws = 0; aclOpExecutor* ex0 = nullptr;
    aclnnMulGetWorkspaceSize(ta, tb, to, &ws, &ex0);
    size_t wsz = ws > 0 ? ws : 16;
    void* wsbuf = pool->alloc(wsz, aa);             // workspace from the same pool

    // warmup + capture
    for (int w=0; w<3; w++) {
        for (int i=0;i<NUM_OPS;i++){ uint64_t w2; aclOpExecutor* e;
            aclnnMulGetWorkspaceSize(ta,tb,to,&w2,&e); aclnnMul(wsbuf,w2,e,aclstream);}
        aclrtSynchronizeStream(aclstream);
    }
    double t0 = now_ms();
    for (int it=0; it<ITERS; it++) {
        for (int i=0;i<NUM_OPS;i++){ uint64_t w2; aclOpExecutor* e;
            aclnnMulGetWorkspaceSize(ta,tb,to,&w2,&e); aclnnMul(wsbuf,w2,e,aclstream);}
        aclrtSynchronizeStream(aclstream);
    }
    double eager = (now_ms()-t0)/ITERS;

    aclmdlRI model = nullptr;
    aclmdlRICaptureBegin(aclstream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL);
    for (int i=0;i<NUM_OPS;i++){ uint64_t w2; aclOpExecutor* e;
        aclnnMulGetWorkspaceSize(ta,tb,to,&w2,&e); aclnnMul(wsbuf,w2,e,aclstream);}
    aclmdlRICaptureEnd(aclstream, &model);
    if (!model) { LOGir << "POOL SELFTEST capture FAILED"; return -1; }

    for (int w=0;w<3;w++){ aclmdlRIExecuteAsync(model,aclstream); aclrtSynchronizeStream(aclstream);}
    double t1 = now_ms();
    for (int it=0; it<ITERS; it++){ aclmdlRIExecuteAsync(model,aclstream); aclrtSynchronizeStream(aclstream);}
    double replay = (now_ms()-t1)/ITERS;

    // correctness a=1,b=3 -> 3
    float ha[16],hb[16],hc[16]; for(int i=0;i<16;i++){ha[i]=1;hb[i]=3;}
    aclrtMemcpy(pa,64,ha,64,ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(pb,64,hb,64,ACL_MEMCPY_HOST_TO_DEVICE);
    aclmdlRIExecuteAsync(model,aclstream); aclrtSynchronizeStream(aclstream);
    aclrtMemcpy(hc,64,po,64,ACL_MEMCPY_DEVICE_TO_HOST);
    bool correct = (hc[0]==3.0f);

    // RETENTION: allocate more from the pool, the earlier captured addresses must
    // be untouched, and replay must stay correct. set b=7 -> out==7.
    void* extra = pool->alloc(bytes, aa); (void)extra;
    for(int i=0;i<16;i++) hb[i]=7;
    aclrtMemcpy(pb,64,hb,64,ACL_MEMCPY_HOST_TO_DEVICE);
    aclmdlRIExecuteAsync(model,aclstream); aclrtSynchronizeStream(aclstream);
    aclrtMemcpy(hc,64,po,64,ACL_MEMCPY_DEVICE_TO_HOST);
    bool retained = (hc[0]==7.0f);

    LOGir << "POOL SELFTEST eager_ms=" << eager << " replay_ms=" << replay
          << " speedup=" << eager/replay << " correct=" << correct
          << " retained=" << retained;

    aclmdlRIDestroy(model);
    aclDestroyTensor(ta); aclDestroyTensor(tb); aclDestroyTensor(to);
    // pool intentionally leaked here (one-shot test); lifecycle handled in Phase D.
    return (correct && retained) ? 1 : 0;
}

// ================= Phase D: capture/replay bundle registry =================
// One bundle per captured graph (one shape). Drives a whole-forward capture:
//   begin_pool -> [python allocs input Var in pool] -> capture_begin ->
//   [python runs net(input).sync()] -> capture_end(out) -> replay(...)*.
// The retained static pool pins every forward allocation at a fixed device
// address so the captured aclmdlRI replays correctly.

struct AclGraphBundle {
    Allocator* pool = nullptr;   // retained static pool for this graph's forward
    aclmdlRI   model = nullptr;  // captured replayable graph
    void*  in_addr  = nullptr;   // fixed device addr of the input Var (in pool)
    size_t in_bytes = 0;
    void*  out_addr = nullptr;   // fixed device addr of the output Var (in pool)
    size_t out_bytes = 0;
    void*  ws = nullptr;         // dedicated retained aclnn workspace for this graph
    uint64_t ws_size = 0;
    void*  saved_ws = nullptr;   // global workspace state saved across the capture
    uint64_t saved_ws_size = 0;
};

static std::vector<AclGraphBundle*> g_acl_bundles;

// Create a graph's retained pool and route this run's allocations into it.
// capturing stays false so any host->device input copy still syncs normally.
int64 acl_graph_begin_pool(int is_temp) {
    auto* b = new AclGraphBundle();
    b->pool = acl_graph_make_pool(is_temp != 0);
    acl_graph_set_active_pool(b->pool);
    g_acl_bundles.push_back(b);
    return (int64)(g_acl_bundles.size() - 1);
}

// Record the input Var's fixed device address (called after the input is
// allocated in the pool, before capture).
void acl_graph_set_input_var(int64 id, int64 in_var_ptr) {
    auto* b = g_acl_bundles[id];
    Var* v = (Var*)in_var_ptr;
    b->in_addr = v->mem_ptr;
    b->in_bytes = v->size;
}

// Begin stream capture. From here every aclnn op on aclstream is recorded and
// run_sync's end-of-run device sync is skipped (acl_graph_capturing).
void acl_graph_capture_begin(int64 id) {
    auto* b = g_acl_bundles[id];
    // Swap in a dedicated retained workspace sized to the warmup max, and freeze
    // it so no aclrtFree/aclrtMalloc (illegal mid-capture) happens. This both
    // keeps the capture valid and makes the graph immune to later eager workspace
    // growth (the global workspace is restored at capture_end).
    b->saved_ws = workspaceAddr;
    b->saved_ws_size = nowWorkSpaceSize;
    b->ws_size = nowWorkSpaceSize > 0 ? nowWorkSpaceSize : 32;
    aclrtMalloc(&b->ws, b->ws_size, ACL_MEM_MALLOC_HUGE_FIRST);
    workspaceAddr = b->ws;
    acl_graph_freeze_workspace = true;
    acl_graph_set_capturing(true);
    aclmdlRICaptureBegin(aclstream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL);
}

// End capture, record the output Var's fixed device address, and stop routing
// allocations to the pool. Returns 1 if a valid model was produced.
int acl_graph_capture_end(int64 id, int64 out_var_ptr) {
    auto* b = g_acl_bundles[id];
    aclError ret = aclmdlRICaptureEnd(aclstream, &b->model);
    acl_graph_set_capturing(false);
    acl_graph_set_active_pool(nullptr);
    // restore the global growable workspace for subsequent eager ops; the
    // dedicated b->ws stays retained and baked into the captured graph.
    acl_graph_freeze_workspace = false;
    workspaceAddr = b->saved_ws;
    nowWorkSpaceSize = b->saved_ws_size;
    Var* v = (Var*)out_var_ptr;
    b->out_addr = v->mem_ptr;
    b->out_bytes = v->size;
    if (ret != 0 || b->model == nullptr)
        LOGir << "ACLGraph capture_end ret=" << (int)ret << " model=" << (b->model != nullptr);
    return b->model != nullptr ? 1 : 0;
}

// Copy a fresh input (a device Var) into the graph's fixed input address.
// ASYNC on aclstream: the following replay is submitted to the same stream and is
// therefore ordered after the copy, and the replay's stream sync covers it. A
// blocking aclrtMemcpy here is ~30ms/157MB at batch32 (it drains the device);
// the async DMA path pipelines it to ~1ms.
void acl_graph_set_input(int64 id, int64 src_var_ptr) {
    auto* b = g_acl_bundles[id];
    Var* v = (Var*)src_var_ptr;
    size_t n = v->size < b->in_bytes ? v->size : b->in_bytes;
    aclrtMemcpyAsync(b->in_addr, b->in_bytes, v->mem_ptr, n,
                     ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
}

// Integrity probe: read the graph's OUTPUT device memory FRESH (blocking D2H,
// bypassing any jittor host-side Var cache) and return the sum of all floats.
// Lets Python verify replay produces correct per-input output at the device level.
double acl_graph_out_sum(int64 id) {
    auto* b = g_acl_bundles[id];
    aclrtSynchronizeStream(aclstream);
    size_t n = b->out_bytes / sizeof(float);
    std::vector<float> host(n);
    aclrtMemcpy(host.data(), b->out_bytes, b->out_addr, b->out_bytes,
                ACL_MEMCPY_DEVICE_TO_HOST);
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += (double)host[i];
    return s;
}

// Replay the captured graph on aclstream and wait for completion.
static int g_replay_err_logged = 0;
void acl_graph_replay(int64 id) {
    auto* b = g_acl_bundles[id];
    aclError ret = aclmdlRIExecuteAsync(b->model, aclstream);
    if (ret != 0 && !g_replay_err_logged) {
        LOGir << "ACLGraph ExecuteAsync ret=" << (int)ret; g_replay_err_logged = 1;
    }
    aclrtSynchronizeStream(aclstream);
}

// Replay without waiting (caller batches the sync).
void acl_graph_replay_async(int64 id) {
    auto* b = g_acl_bundles[id];
    aclmdlRIExecuteAsync(b->model, aclstream);
}

} // jittor
