"""Physical backing for the fixed DIRECT verify graph addresses on one CUDA GPU."""

from __future__ import annotations

from sglang.srt.utils.cuda_vmm_utils import (
    VmmReservation,
    align_up,
    check_drv,
    get_allocation_granularity,
    make_device_allocation_prop,
    make_rw_access_desc,
    tensor_from_pointer,
)


class DirectVerifyPages:
    """Reserve [layer, lease, block, byte] once. Map only committed prefixes.

    Only the host scheduler changes mappings, outside capture and replay. One
    granule at the start of each layer stays mapped for Triton's pointer check
    during warmup/capture (real=0). The graph never reads the rest until the
    corresponding lease has been prepared. No kernel sees a different stride.
    """

    def __init__(self, layers, leases, blocks, item_bytes, device):
        from cuda.bindings import driver

        self._driver = driver
        self._prop = make_device_allocation_prop(device.index, handle_types=None)
        self._access = [make_rw_access_desc(device.index)]
        granule = get_allocation_granularity(self._prop)
        self._span = blocks * item_bytes
        if self._span % granule:
            raise ValueError("DIRECT lease stride must be CUDA VMM granule aligned")
        self._layers = layers
        self._stride = leases * self._span
        self._item_bytes = item_bytes
        self._chunk = align_up(8 << 20, granule)
        self._minimum = [granule] + [0] * (leases - 1)
        self._mapped = self._minimum.copy()
        self._keep_limit = 0
        self._retired = set()
        self._remaining = 0
        self._extents = [[] for _ in range(leases)]
        self._va = VmmReservation(layers * self._stride, self._prop, device.index)
        try:
            for layer in range(layers):
                self._va.map(layer * self._stride, granule, retain_handle=False)
            self.tensor = tensor_from_pointer(
                self._va.base, self._va.size,
                shape=(layers, leases, blocks, item_bytes), device_id=device.index,
            )
        except BaseException:
            self._va.close()
            raise

    @property
    def mapped_bytes(self):
        return self._layers * sum(self._mapped)

    def set_keep_limit(self, tokens: int) -> None:
        if tokens < 0 or tokens > 4 * (self._span // self._item_bytes):
            raise ValueError("DIRECT retained prefix exceeds a lease")
        self._keep_limit = (tokens // 4) * self._item_bytes

    def prepare(self, slot: int, committed: int) -> None:
        # Called once at handoff, after reset() has invalidated the old tags.
        # A shorter request must not inherit another request's high-water mark.
        if slot == 0 and self._mapped[0] > self._minimum[0]:
            required = (committed // 4) * self._item_bytes
            if required <= self._minimum[0] or align_up(required, self._chunk) < self._mapped[0]:
                self.release(0)
        self.ensure(slot, committed)

    def flush_retired(self) -> None:
        """Release drained secondary mappings before admission or at batch end."""
        while self._retired:
            self.release(next(iter(self._retired)))
        self._remaining = 0

    def advance(self) -> None:
        """Bound the delay from the first retired slot, independent of later exits."""
        if self._retired:
            if not self._remaining:
                self.flush_retired()
            else:
                self._remaining -= 1

    def retire(self, slot: int, *, grace: int = 0) -> None:
        # No outstanding request, or immediate-release policy.
        if not grace:
            self.flush_retired()
        # Only the first backing may survive an empty batch. Never retain
        # logical tags or transfer ownership of a still-mapped secondary.
        if slot == 0 and self._mapped[0] <= self._keep_limit:
            return
        if grace and slot and 0 < self._mapped[slot] <= self._keep_limit:
            if not self._retired:
                self._remaining = grace
            self._retired.add(slot)
            return
        self.release(slot)

    def ensure(self, slot: int, committed: int) -> None:
        # The last 0..3 tokens live in the ring. Proposals have separate rows.
        required = (committed // 4) * self._item_bytes
        start = self._mapped[slot]
        if required <= start:
            return
        if required > self._span:
            raise ValueError("DIRECT prefix exceeds its reserved VA")
        end = min(self._span, align_up(required, self._chunk))
        extents = self._extents[slot]
        old_count = len(extents)
        try:
            for layer in range(self._layers):
                addr = self._va.base + layer * self._stride + slot * self._span + start
                self._map(addr, end - start, extents)
        except BaseException:
            self._unmap_to(extents, old_count)
            raise
        self._mapped[slot] = end

    def _map(self, addr, size, extents):
        # VmmReservation owns the permanent anchors. The lease owns these
        # independently releasable tails, including any partial growth on error.
        drv = self._driver
        handle = check_drv(drv.cuMemCreate(size, self._prop, 0), "verify cuMemCreate")
        try:
            check_drv(drv.cuMemMap(addr, size, 0, handle, 0), "verify cuMemMap")
            extents.append((addr, size))
            check_drv(drv.cuMemSetAccess(addr, size, self._access, 1), "verify cuMemSetAccess")
        finally:
            check_drv(drv.cuMemRelease(handle), "verify cuMemRelease")

    def _unmap_to(self, extents, count):
        while len(extents) > count:
            addr, size = extents[-1]
            check_drv(self._driver.cuMemUnmap(addr, size), "verify cuMemUnmap")
            extents.pop()

    def release(self, slot: int) -> None:
        """Caller has drained the lease. Reset cache tags before the next use."""
        self._unmap_to(self._extents[slot], 0)
        self._mapped[slot] = self._minimum[slot]
        self._retired.discard(slot)

    def close(self):
        for slot in range(len(self._extents)):
            self.release(slot)
        self._va.close()
