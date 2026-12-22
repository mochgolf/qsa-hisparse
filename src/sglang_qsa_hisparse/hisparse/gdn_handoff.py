"""Single live GDN snapshot in the fixed-width TP1 verify graph."""

from contextvars import ContextVar

import torch


capturing = ContextVar("qsa_gdn_handoff_capture", default=None)


class GDNHandoff:
    """Only the next replay may read the previous verify scratch in place."""

    def __init__(self, device):
        self.step = torch.full((1,), -1, device=device, dtype=torch.int32)
        self.layers = set()
        self.layout = None
        self.pending = None

    def covers(self, dst, src):
        # All recurrent layers must have captured the new input path. Conv
        # windows, PLE state and track destinations always keep their own copy.
        if (
            dst.ndim != 5 or src.ndim != 6
            or dst.shape[2:] != (32, 128, 128)
            or src.shape[2:] != (4, 32, 128, 128)
            or not dst.is_contiguous() or not src.is_contiguous()
            or dst.dtype != torch.float32 or src.dtype != torch.float32
        ):
            return False
        layout = (dst.data_ptr(), src.data_ptr(), dst.shape, src.shape)
        if layout != self.layout:
            if len(self.layers) != len(dst) or len(src) != len(dst):
                return False
            if {(d.data_ptr(), s.data_ptr()) for d, s in zip(dst, src)} != self.layers:
                return False
            self.layout = layout
        return True

    def defer(self, lease, scatter, dst, src, indices, steps):
        if self.pending is not None:
            raise RuntimeError("previous GDN verify state still owns the scratch")
        # The state index may be a view of a graph metadata buffer. Preserve
        # it across planning of a different batch, which can refill that buffer.
        self.pending = (lease, scatter, dst, src, indices.clone(), steps.clone())

    def flush(self):
        if self.pending is not None:
            _, scatter, dst, src, indices, steps = self.pending
            scatter(dst, src, indices, steps, None)
            self.pending = None

    def prepare(self, lease):
        if self.pending is not None and self.pending[0] is lease:
            self.step.copy_(self.pending[-1])
            self.pending = None
            return True
        self.flush()
        self.step.fill_(-1)
        return False
