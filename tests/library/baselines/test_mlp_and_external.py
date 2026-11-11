"""MLP copies, budget helpers and the external-library wrappers."""
import sys
from pathlib import Path

import pytest
import torch

import minimal_kan.baselines as NB
import _legacy  # noqa: F401  (sys.path to the frozen former implementations)
from mk_legacy import gb_edges_own as OLD_EO
from mk_legacy import kan2_competitor_nets as OLD_KN

sys.path.insert(0, str(Path(__file__).parent))
from _old import t13core

DT = torch.float64


def _x(n_in, n=23, seed=2):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, n_in, generator=g, dtype=DT)


@pytest.mark.parametrize("act", ["tanh", "relu", "silu", "gelu"])
def test_mlp_matches_kan2_and_grant_bench(act):
    for Old in (OLD_KN.MLP, OLD_EO.MLP):
        torch.manual_seed(21)
        old = Old([3, 8, 8, 2], act)
        torch.manual_seed(21)
        new = NB.MLP([3, 8, 8, 2], act)
        for (ko, po), (kn, pn) in zip(old.named_parameters(), new.named_parameters()):
            assert ko == kn and torch.equal(po, pn)
        x = _x(3)
        assert torch.equal(new(x), old(x))
        assert new.n_params() == sum(p.numel() for p in old.parameters())


def test_mlp_matches_t13():
    T = t13core()
    torch.manual_seed(23)
    old = T.MLP(4, 2, 7, "silu")
    torch.manual_seed(23)
    new = NB.MLP.from_depth(4, 2, 7, "silu", squeeze_output=True)
    x = _x(4)
    assert torch.equal(new(x), old(x))
    assert new(x).shape == (23,)
    assert new.n_params() == T.n_params(old) == T.mlp_param_count(4, 2, 7)


def test_param_count_helpers():
    T = t13core()
    for n_in, n_out, depth, width in [(1, 1, 1, 5), (3, 2, 3, 17)]:
        c = NB.mlp_param_count(n_in, n_out, depth, width)
        assert c == OLD_KN.mlp_param_count(n_in, n_out, depth, width)
        assert c == OLD_EO.mlp_param_count(n_in, n_out, depth, width)
    for budget in (10, 97, 513, 4000):
        assert NB.mlp_width_for_budget(2, 1, 2, budget) == OLD_KN.mlp_width_for_budget(2, 1, 2, budget)
        w, _ = NB.mlp_width_for_budget(2, 1, 2, budget, max_width=399)
        assert w == T.mlp_width(2, 2, budget)
    with pytest.raises(ValueError):
        NB.MLP([2, 1], "nope")


def test_external_wrappers_build_and_run():
    pytest.importorskip("efficient_kan")
    pytest.importorskip("kan")
    from mk_legacy import gb_edges_ext as OLD_EXT
    prev = torch.get_default_dtype()
    torch.set_default_dtype(DT)
    try:
        for base in (True, False):
            torch.manual_seed(29)
            old = OLD_EXT.EffKANNet([2, 3, 1], 5, base=base)
            torch.manual_seed(29)
            new = NB.EffKANNet([2, 3, 1], 5, base=base)
            x = _x(2).clamp(-1, 1)
            assert torch.equal(new(x), old(x))
            torch.manual_seed(31)
            old = OLD_EXT.PykanNet([2, 3, 1], 5, base=base)
            torch.manual_seed(31)
            new = NB.PykanNet([2, 3, 1], 5, base=base)
            assert torch.equal(new(x), old(x))
            assert sum(p.numel() for p in new.parameters()) == sum(p.numel() for p in old.parameters())
    finally:
        torch.set_default_dtype(prev)
