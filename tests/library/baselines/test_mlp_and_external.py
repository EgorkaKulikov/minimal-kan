"""MLP copies, budget helpers and the external-library wrappers.

The former side is a golden fixture (tests/library/data/golden/baselines_mlp.*), produced by the former
kan2 competitor nets, grant_bench edges_own / edges_ext and paper-ml/T-ML-13/t13core with exactly these
inputs and seeds.
"""
import pytest
import torch

import minimal_kan.baselines as NB
from mk_golden import load

DT = torch.float64
A, V = load("baselines_mlp")


def _x(n_in, n=23, seed=2):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, n_in, generator=g, dtype=DT)


@pytest.mark.parametrize("act", ["tanh", "relu", "silu", "gelu"])
def test_mlp_matches_kan2_and_grant_bench(act):
    for tag in ("kan2", "gb"):
        k = f"mlp/{act}/{tag}"
        torch.manual_seed(21)
        new = NB.MLP([3, 8, 8, 2], act)
        names = V[k + "/param_names"]
        assert [n for n, _ in new.named_parameters()] == names
        for n, p in new.named_parameters():
            assert torch.equal(p.detach(), A[f"{k}/param/{n}"])
        assert torch.equal(new(_x(3)).detach(), A[k + "/out"])
        assert new.n_params() == V[k + "/n_params"]


def test_mlp_matches_t13():
    torch.manual_seed(23)
    new = NB.MLP.from_depth(4, 2, 7, "silu", squeeze_output=True)
    x = _x(4)
    assert torch.equal(new(x).detach(), A["t13/out"])
    assert new(x).shape == (23,)
    assert new.n_params() == V["t13/n_params"] == V["t13/mlp_param_count"]


def test_param_count_helpers():
    for c in [(1, 1, 1, 5), (3, 2, 3, 17)]:
        n = NB.mlp_param_count(*c)
        assert n == V[f"count/kan2/{c}"] == V[f"count/gb/{c}"]
    for budget in (10, 97, 513, 4000):
        assert list(NB.mlp_width_for_budget(2, 1, 2, budget)) == V[f"width_kan2/{budget}"]
        w, _ = NB.mlp_width_for_budget(2, 1, 2, budget, max_width=399)
        assert w == V[f"width_t13/{budget}"]
    # hand values of mlp_width_for_budget and the rejection of an unknown activation: test_review_v2_ci_baselines (CI)


def test_external_wrappers_build_and_run():
    pytest.importorskip("efficient_kan")
    pytest.importorskip("kan")
    prev = torch.get_default_dtype()
    torch.set_default_dtype(DT)
    try:
        for base in (True, False):
            x = _x(2).clamp(-1, 1)
            torch.manual_seed(29)
            new = NB.EffKANNet([2, 3, 1], 5, base=base)
            assert torch.equal(new(x).detach(), A[f"ext/effkan/{base}/out"])
            torch.manual_seed(31)
            new = NB.PykanNet([2, 3, 1], 5, base=base)
            assert torch.equal(new(x).detach(), A[f"ext/pykan/{base}/out"])
            assert sum(p.numel() for p in new.parameters()) == V[f"ext/pykan/{base}/n_params"]
    finally:
        torch.set_default_dtype(prev)
