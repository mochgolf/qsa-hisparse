"""Fixed-width staging for the small inputs of one QSA draft row."""

import torch
import triton
import triton.language as tl


_SHAPES = ((1,), (2,), (1,), (1, 1), (1, 1), (1,), (3, 1))
_ELEMENTS = (1, 2, 1, 1, 1, 1)


@triton.jit
def _copy_draft_fields(sources, destinations, SRC_MROPE: tl.constexpr, DST_MROPE: tl.constexpr):
    for field in tl.static_range(6):
        src = sources[field]
        dst = destinations[field]
        if field == 1:
            offsets = tl.arange(0, 2)
            tl.store(dst + offsets, tl.load(src + offsets))
        elif field == 3:
            # top-k probabilities are copied as bits, including signed zero.
            src_bits = src.to(tl.pointer_type(tl.uint32))
            dst_bits = dst.to(tl.pointer_type(tl.uint32))
            tl.store(dst_bits, tl.load(src_bits))
        else:
            tl.store(dst, tl.load(src))
    if len(sources) == 7:
        rows = tl.arange(0, 4)
        positions = tl.load(sources[6] + rows * SRC_MROPE, rows < 3, 0)
        tl.store(destinations[6] + rows * DST_MROPE, positions, rows < 3)


def copy_tp1_draft_inputs(dsts, srcs):
    """Return false for other layouts so the native copy can handle them."""
    fields = len(dsts)
    if fields not in (6, 7) or fields != len(srcs):
        return False
    device = dsts[0].device
    if device.type != "cuda":
        return False

    intervals = []
    src_mrope = dst_mrope = 0
    integers = (torch.int32, torch.int64)
    for field, (dst, src) in enumerate(zip(dsts, srcs, strict=True)):
        allowed = (torch.float32,) if field == 3 else integers
        for tensor in (dst, src):
            if (
                tensor.device != device or tensor.shape != _SHAPES[field]
                or tensor.dtype not in allowed or tensor.requires_grad or tensor.is_neg()
            ):
                return False
            if field == 6:
                stride = tensor.stride(0)
                if stride < 1 or tensor.stride(1) != 1:
                    return False
                elements = 2 * stride + 1
            else:
                if not tensor.is_contiguous():
                    return False
                elements = _ELEMENTS[field]
            first = tensor.data_ptr()
            intervals.append((first, first + elements * tensor.element_size()))
        if field == 6:
            src_mrope = src.stride(0)
            dst_mrope = dst.stride(0)

    # Each field can run independently inside the warp.
    intervals.sort()
    if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        return False
    _copy_draft_fields[(1,)](
        tuple(srcs), tuple(dsts), src_mrope, dst_mrope, num_warps=1,
    )
    return True
