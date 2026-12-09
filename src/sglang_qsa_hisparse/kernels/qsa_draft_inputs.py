"""Reuse the native copy descriptor for a draft graph's fixed destination views."""

from sglang.kernels.ops.memory.small_field_copy import SmallFieldCopyPlan


class DraftInputCopies:
    def __init__(self, buffers, steps=2):
        self.buffers = buffers
        self._shapes = ((1,), (steps,), (1,), (1, 1), (1, 1), (1,), (3, 1))
        self._plans = {}

    def copy(self, dsts, srcs):
        fields = len(dsts)
        if fields not in (6, 7) or fields != len(srcs):
            return False

        # These are fresh views of graph-owned buffers. Reuse a descriptor
        # only while the addresses and layouts agree with the previous call.
        signature = []
        for dst, shape in zip(dsts, self._shapes):
            if dst.shape != shape or dst.requires_grad or dst.is_neg() or dst.is_conj():
                return False
            signature.append((dst.data_ptr(), dst.stride(), dst.dtype, dst.get_device()))

        cached = self._plans.get(fields)
        if cached is not None and cached[0] == signature:
            return cached[1](dsts, srcs)

        plan = SmallFieldCopyPlan()
        if not plan(dsts, srcs):
            return False
        self._plans[fields] = (signature, plan)
        return True
