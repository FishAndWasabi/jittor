// ***************************************************************
// ACLGraph (aclmdlRICapture) capture/replay integration hooks.
//
// These are core-side symbols shared with the fast ACL module. They are
// DEFAULT-INERT: with acl_graph_active_pool == nullptr and
// acl_graph_capturing == false, Executor::run_sync behaves bit-identically to a
// build without this feature. The fast module (extern/acl/acl_graph.cc) flips
// them during a capture window and restores them afterwards.
//
// Why the pool factory lives in core: SFRLAllocator's vtable
// (_ZTVN6jittor13SFRLAllocatorE) is not resolvable from the separately-dlopen'd
// ACL module, so `new SFRLAllocator` must be constructed here. The module holds
// only the returned Allocator* and uses it through the base interface.
// ***************************************************************
#pragma once
#include "common.h"
#include "mem/allocator.h"

namespace jittor {

// non-null only during a capture window -> run_sync allocates every Var from
// this retained static pool so device addresses are fixed and survive into replay.
EXTERN_LIB Allocator* acl_graph_active_pool;

// true only during a capture window -> run_sync skips its end-of-run device
// sync (a device sync would break an in-progress stream capture).
EXTERN_LIB bool acl_graph_capturing;

// Build a dedicated static pool over the live device allocator's raw underlying
// (free_ratio=1 so it never returns memory to the underlying while a graph is
// alive). Callable from the fast ACL module.
Allocator* acl_graph_make_pool(bool is_temp=false);
// Release a pool built by acl_graph_make_pool (gc + delete).
void acl_graph_free_pool(Allocator* p);

// The fast ACL module flips the capture state through these core setters (it
// cannot bind the core data globals above directly; only core functions resolve
// across the module boundary). executor.cc reads the globals directly.
void acl_graph_set_active_pool(Allocator* p);
void acl_graph_set_capturing(bool c);

} // jittor
