"""Inference-time cache refresh must not poison the next training step."""
import pytest
import torch

from minimal_kan.basis import LocalTrig
from minimal_kan.nn import EdgeSpec, KANLayer

DT = torch.float64


@pytest.mark.parametrize("kind", ["theta", "interp", "nodes", "schoenberg"])
@pytest.mark.parametrize("freeze", [False, True])
def test_nodal_training_can_resume_after_inference_cache_refresh(kind, freeze):
    gen = LocalTrig(1.3, trainable=True)
    layer = KANLayer(1, 1, EdgeSpec(gen, n=4, param="nodal", qi_kind=kind))
    layer.reset_parameters(torch.Generator().manual_seed(31))
    x = torch.tensor([[-.71], [-.21], [.13], [.62]], dtype=DT)
    with torch.no_grad():
        gen.gamma.fill_(2.7)
    if freeze:
        gen.requires_grad_(False)
    with torch.inference_mode():
        prediction = layer(x).tolist()
    # The refreshed cache must support both gradients in the nodal values
    # and (when unfrozen) gradients in the generating space.
    opt = torch.optim.SGD(layer.parameters(), lr=.01)
    actual = layer(x)
    torch.testing.assert_close(actual, torch.tensor(prediction, dtype=DT), atol=1e-12, rtol=1e-12)
    loss = (actual - .3).square().mean()
    loss.backward()
    assert torch.isfinite(layer.params[0].grad).all()
    assert torch.count_nonzero(layer.params[0].grad) > 0
    if freeze:
        assert gen.gamma.grad is None
    else:
        assert gen.gamma.grad is not None and torch.isfinite(gen.gamma.grad)
    opt.step()
    assert (layer(x) - .3).square().mean() < loss.detach()
