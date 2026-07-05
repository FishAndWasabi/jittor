"""ACL nearest-neighbour 2D upsample.

jittor's default Upsample/interpolate lowers to a `reindex`, which has no ACL
kernel and therefore runs on the host CPU (NPU idle) -- a dominant cost in
detector FPNs. This routes nearest-mode upsample to CANN's
aclnnUpsampleNearest2d so it runs on the NPU. Falls back to the caller's
generic path for non-nearest modes.
"""
import jittor as jt

_HDR = r'''
#include <acl/acl.h>
#include "aclnnop/aclnn_upsample_nearest_2d.h"
#include "acl/aclops/aclops.h"
namespace jittor {
    extern aclrtStream aclstream;
    extern void* workspaceAddr;
    extern void mallocWorkSpace(uint64_t size);
}
'''

# in0: self [N,C,H,W] ; out0: [N,C,OH,OW]
_SRC = r'''
    using namespace jittor;
    int64_t N = in0->shape[0], C = in0->shape[1], H = in0->shape[2], W = in0->shape[3];
    int64_t OH = out0->shape[2], OW = out0->shape[3];
    auto selfT = aclCreateTensor(
        (int64_t[]){N,C,H,W}, 4, ACL_FLOAT,
        (int64_t[]){C*H*W, H*W, W, 1}, 0, ACL_FORMAT_NCHW, (int64_t[]){N,C,H,W}, 4,
        in0->mem_ptr);
    auto outT = aclCreateTensor(
        (int64_t[]){N,C,OH,OW}, 4, ACL_FLOAT,
        (int64_t[]){C*OH*OW, OH*OW, OW, 1}, 0, ACL_FORMAT_NCHW, (int64_t[]){N,C,OH,OW}, 4,
        out0->mem_ptr);
    int64_t osz[2] = { OH, OW };
    auto outSize = aclCreateIntArray(osz, 2);
    uint64_t ws = 0; aclOpExecutor* exe = nullptr;
    auto st = aclnnUpsampleNearest2dGetWorkspaceSize(selfT, outSize, outT, &ws, &exe);
    if (st != 0) { LOGir << "aclnnUpsampleNearest2d getws failed:" << st; }
    // Use the shared global workspace (mallocWorkSpace), NOT a private
    // aclrtMalloc/aclrtFree per call: those are illegal inside an ACLGraph stream
    // capture and silently corrupt the graph (wrong output + ~1.7s fault-retry at
    // large batch where ws>0). During capture this resolves to the frozen
    // dedicated workspace; in eager it reuses the persistent global buffer.
    if (ws > 0) mallocWorkSpace(ws);
    st = aclnnUpsampleNearest2d(workspaceAddr, ws, exe, aclstream);
    if (st != 0) { LOGir << "aclnnUpsampleNearest2d run failed:" << st; }
'''


def upsample_nearest2d_acl(x, out_h, out_w):
    # jittor Vars are logically contiguous (no strided views), so NCHW strides
    # in the op are valid after the float32 cast materializes the data.
    x = x.float32()
    n, c, _, _ = x.shape
    out = jt.code([(n, c, int(out_h), int(out_w))], ["float32"], [x],
                  cuda_header=_HDR, cuda_src=_SRC)
    return out[0] if isinstance(out, (list, tuple)) else out
