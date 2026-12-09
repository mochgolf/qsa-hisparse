"""Select the fixed draft input staging layout for the TP1 P2 replay."""

import os
from contextvars import ContextVar

from sglang.srt.runtime_context import get_parallel

from sglang_qsa_hisparse.features import HISPARSE
from sglang_qsa_hisparse.kernels.qsa_draft_inputs import DraftInputCopies
from sglang_qsa_hisparse.patching import patch


_RUNNER = "sglang.srt.speculative.eagle_draft_cuda_graph_runner.EAGLEDraftCudaGraphRunner"
_COPY = "sglang.kernels.ops.memory.small_copy.try_small_copy"
_draft_copy = ContextVar("qsa_tp1_draft_input_copy", default=None)


@patch(
    f"{_RUNNER}.execute",
    "around",
    feature=HISPARSE,
    row="D16",
    reason="Limit fixed input staging to single-request, unpadded TP1 P2 drafting.",
)
def _scope_draft_copy(original, self, forward_batch):
    if (
        os.environ.get("SGLANG_QSA_TP1_DRAFT_INPUT_COPY") != "1"
        or os.environ.get("SGLANG_QSA_HISPARSE_V3") != "p2-offload"
        or forward_batch.batch_size != 1
        or not forward_batch.forward_mode.is_decode()
        or not self.disable_padding
        or self.captured_req_width != 1
        or self.speculative_num_steps not in (2, 3, 4)
        or get_parallel().tp_size != 1
    ):
        return original(self, forward_batch)

    plans = getattr(self, "_qsa_draft_input_copies", None)
    if plans is None or plans.buffers is not self.buffers:
        plans = self._qsa_draft_input_copies = DraftInputCopies(self.buffers, self.speculative_num_steps)
    token = _draft_copy.set(plans)
    try:
        return original(self, forward_batch)
    finally:
        _draft_copy.reset(token)


@patch(
    _COPY,
    "around",
    feature=HISPARSE,
    row="D16",
    depends=(
        "sglang.srt.model_executor.runner_utils.buffers._grouped_foreach_copy_",
        "sglang.kernels.ops.memory.small_field_copy.SmallFieldCopyPlan.__call__",
    ),
    reason="Reuse the native descriptor for the draft's fixed destination views.",
)
def _draft_graph_copy(original, dsts, srcs):
    plans = _draft_copy.get()
    if plans is not None and plans.copy(dsts, srcs):
        return True
    return original(dsts, srcs)
