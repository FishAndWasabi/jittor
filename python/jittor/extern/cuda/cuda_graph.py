"""CUDA Graph capture/replay wrapper for Jittor's CUDA backend.

CUDA analogue of extern/acl/acl_graph.py. Eliminates per-op host dispatch by
capturing a fixed-shape forward once (cudaStreamBeginCapture on the per-thread
stream) and replaying it with cudaGraphLaunch -- collapsing ~ tens of ms of host
dispatch to a single graph launch. On yolov8n/v10n/v11n b1 this is a 5-6x
forward speedup (see the fork's CUDA Graph notes).

Requires jittor built with per-thread streams (opt-in: set the env
`JT_ENABLE_PER_THREAD_STREAM=1` before importing jittor / building) so kernels +
cudnn + cublas + cuTT share one capturable stream. Without it, capture() fails and
the caller should fall back to eager.

Constraints:
  * one captured graph at a time (fixed input shape); re-capture for a new shape;
  * the captured region must contain no host op that syncs/allocates mid-capture
    -- for detectors, run warmup first so anchors/algo/cuTT plans are all cached;
  * NMS / postprocess stays outside (dynamic box count) and runs eagerly.

Usage:
    from jittor.extern.cuda.cuda_graph import CudaGraphModule, cuda_graph_supported
    g = CudaGraphModule(lambda x: net(x)[0]).capture(sample)   # one fixed shape
    y = g(new_input)                                            # replay
"""
import numpy as np
import jittor as jt


def cuda_graph_supported():
    """True if the CUDA runtime supports stream capture (>= 10.1)."""
    try:
        return bool(jt.cudnn.cuda_graph_supported())
    except Exception:
        return False


def _route_streams():
    """Route cudnn/cublas onto the per-thread stream (idempotent)."""
    jt.cudnn.cuda_graph_set_streams()
    try:
        jt.cublas.set_stream_per_thread()
    except Exception:
        pass  # cublas module may be absent if no matmul has been used yet


def _as_var(x):
    return x if isinstance(x, jt.Var) else jt.array(x)


class CudaGraphModule:
    """Capture a fixed-shape CUDA forward once and replay it on later calls.

    feature_fn: x(Var) -> Var. The forward to capture; its result Var is the graph
        output. For a detector pass the raw-prediction forward (net(x)[0]); keep
        NMS outside.
    warmup:      eager iters before capture (compile kernels, cache conv algos /
        cuTT plans / detector anchors).
    pool_warmup: forwards run inside the capture pool so every device block is
        cached (capture must not allocate from the OS mid-capture).
    """

    def __init__(self, feature_fn, warmup=10, pool_warmup=3):
        assert jt.flags.use_cuda, "CudaGraphModule requires jt.flags.use_cuda"
        assert cuda_graph_supported(), "CUDA runtime has no stream capture"
        self.feature_fn = feature_fn
        self.n_warmup = warmup
        self.n_pool_warmup = pool_warmup
        self._inp = None
        self._out = None
        self._captured = False

    @staticmethod
    def _pick(y):
        return y[0] if isinstance(y, (list, tuple)) else y

    def capture(self, sample):
        """Capture the forward at the shape of `sample` (numpy array or Var)."""
        _route_streams()
        sample_np = sample.numpy() if isinstance(sample, jt.Var) \
            else np.asarray(sample, dtype=np.float32)
        with jt.no_grad():
            # 1. eager warmup: compile kernels, cache conv algos + cuTT plans + anchors
            x = jt.array(sample_np)
            for _ in range(self.n_warmup):
                self._pick(self.feature_fn(x)).sync()
            jt.sync_all(True)
            # 2. retained static pool: allocations land at fixed device addresses
            jt.cudnn.cuda_graph_begin_pool()
            inp = jt.array(sample_np); inp.sync()
            jt.cudnn.cuda_graph_set_input_var(int(inp.var_ptr))
            # 3. pool warmup: cache every block so capture allocates nothing
            for _ in range(self.n_pool_warmup):
                self._pick(self.feature_fn(inp)).sync()
            jt.sync_all(True)
            # 4. capture
            jt.cudnn.cuda_graph_capture_begin()
            out = self._pick(self.feature_fn(inp)); out.sync()
            ok = jt.cudnn.cuda_graph_capture_end()
            if not ok:
                jt.cudnn.cuda_graph_end_pool()
                raise RuntimeError("CUDA Graph capture failed (see log)")
            # 5. materialize once (capture only records; the first replay computes)
            jt.cudnn.cuda_graph_replay()
        self._inp, self._out = inp, out
        self._captured = True
        return self

    def replay(self):
        """Replay with the current fixed input (no new data)."""
        jt.cudnn.cuda_graph_replay()
        return self._out

    def __call__(self, x):
        """Copy x into the fixed input, replay, and return the output Var."""
        assert self._captured, "call capture() first"
        xv = _as_var(x)
        if xv.dtype != self._inp.dtype:
            xv = xv.cast(self._inp.dtype)
        xv.sync()
        jt.cudnn.cuda_graph_set_input(int(xv.var_ptr))
        jt.cudnn.cuda_graph_replay()
        return self._out
