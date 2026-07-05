"""ACLGraph (aclmdlRICapture) capture/replay wrapper for Jittor's Ascend backend.

Eliminates per-op host dispatch on the NPU by capturing a fixed-shape forward
once (into an aclmdlRI) and replaying it with `aclmdlRIExecuteAsync`. Backed by
the core-side static pool + gated executor hooks + the @pyjt surface in
`extern/acl/acl_graph.cc`.

Usage (graph-mode split -- capture the pure-NPU part, decode eagerly):

    from jittor.extern.acl.acl_graph import AclGraphModule, acl_graph_supported
    g = AclGraphModule(feature_fn=lambda x: pure_npu_forward(x),
                       decode_fn=lambda feat: eager_decode(feat))
    g.capture(sample_input)          # one fixed shape
    y = g(new_input)                 # replay + eager decode

Constraints (see acl_graph.cc / the integration notes):
  * one graph per input shape;
  * everything the graph must reproduce has to run on the NPU stream -- host ops
    (arange / freshly-built constants / anchor generation) inside the capture
    window are NOT recorded, so keep them out (precompute + reuse before capture);
  * no op inside the captured region may aclrtMalloc/aclrtFree device memory.
"""
import jittor as jt


def _mod():
    from jittor.extern.acl import acl_compiler
    return acl_compiler.mod


def acl_graph_supported():
    """True if the CANN driver exports the aclmdlRICapture symbols."""
    try:
        return bool(_mod().acl_graph_supported())
    except Exception:
        return False


def _as_var(x):
    return x if isinstance(x, jt.Var) else jt.array(x)


class AclGraphModule:
    """Capture a fixed-shape NPU forward once and replay it on later calls.

    feature_fn: x(Var) -> Var. The pure-NPU part to capture; its result Var is the
        graph output. Must contain no host ops / device malloc (see module doc).
    decode_fn:  Var -> anything. Optional cheap tail run eagerly on the replayed
        output each call (e.g. a detector's box decode). None => return raw output.
    warmup:      eager iters before capture (compile kernels, grow the workspace).
    pool_warmup: forwards run inside the capture pool so every device block is
        cached (capture must not allocate from the OS mid-capture).
    """

    def __init__(self, feature_fn, decode_fn=None, warmup=5, pool_warmup=2):
        assert jt.flags.use_acl, "AclGraphModule requires jt.flags.use_acl"
        self.feature_fn = feature_fn
        self.decode_fn = decode_fn
        self.n_warmup = warmup
        self.n_pool_warmup = pool_warmup
        self.gid = None
        self._inp = None      # fixed input Var (in pool)
        self._out = None      # fixed output Var (in pool)
        self._captured = False

    def capture(self, sample):
        """Capture the forward at the shape of `sample` (numpy array or Var)."""
        M = _mod()
        import numpy as np
        sample_np = sample.numpy() if isinstance(sample, jt.Var) else np.asarray(sample)

        # 1. eager warmup: compile all kernels, cache any shape-derived constants
        #    (e.g. detector anchors), and grow the global aclnn workspace to its max.
        x = jt.array(sample_np)
        for _ in range(self.n_warmup):
            self.feature_fn(x).sync()
        jt.sync_all(True)

        # 2. open a retained static pool; allocations of subsequent forwards land
        #    in it at fixed device addresses.
        gid = M.acl_graph_begin_pool(0)
        inp = jt.array(sample_np); inp.sync()
        M.acl_graph_set_input_var(gid, int(inp.var_ptr))

        # 3. pool warmup: cache every device block so capture allocates nothing.
        for _ in range(self.n_pool_warmup):
            self.feature_fn(inp).sync()
        w = None
        jt.sync_all(True)

        # 4. capture the forward (frozen dedicated workspace swapped in by the C++).
        M.acl_graph_capture_begin(gid)
        out = self.feature_fn(inp); out.sync()
        ok = M.acl_graph_capture_end(gid, int(out.var_ptr))
        if ok != 1:
            raise RuntimeError("ACLGraph capture failed (no model produced)")

        # 5. materialize once (capture only records; the first replay computes).
        M.acl_graph_replay(gid)

        self.gid, self._inp, self._out = gid, inp, out
        self._captured = True
        return self

    def replay(self):
        """Replay the captured graph with the current fixed input (no new data)."""
        _mod().acl_graph_replay(self.gid)
        return self._out

    def __call__(self, x):
        """Copy x into the fixed input, replay, and run the eager decode tail."""
        assert self._captured, "call capture() first"
        M = _mod()
        xv = _as_var(x); xv.sync()
        M.acl_graph_set_input(self.gid, int(xv.var_ptr))
        M.acl_graph_replay(self.gid)
        return self.decode_fn(self._out) if self.decode_fn is not None else self._out
