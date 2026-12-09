import pytest
import torch


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires SM89",
)
@pytest.mark.parametrize("rows", [1, 4, 5])
def test_draft_head_applies_the_scale_to_each_output_row(rows):
    from sglang_qsa_hisparse.kernels.ada_draft_head import project_draft_head

    rng = torch.Generator(device="cuda").manual_seed(411)
    q = torch.randint(-127, 128, (128, 2048), dtype=torch.int8, device="cuda", generator=rng)
    x = torch.randint(-63, 64, (rows, 2048), device="cuda", generator=rng).bfloat16()
    scales = torch.full((128,), 0.03125, dtype=torch.float32, device="cuda")
    scales[::2] *= 2
    expected = ((x.double() @ q.double().T) * scales.double()).bfloat16()
    actual = project_draft_head(x, q, scales)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
