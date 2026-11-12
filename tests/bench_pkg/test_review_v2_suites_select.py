"""AR-4: approx_e train_best selects on a validation split by default; test data only with legacy_stop_on_test."""
from pathlib import Path

import torch
import yaml

from minimal_kan_bench.suites.approx_e import _md_fit as MF

ROOT = Path(__file__).resolve().parents[2]
N_TEST = 37


class _Target:
    d = 1

    def __call__(self, x):
        return torch.sin(3.0 * x[:, 0])


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(1, 8, dtype=torch.float64)
        self.out = torch.nn.Linear(8, 1, dtype=torch.float64)
        self.sizes = []

    def reset_parameters(self, gen):
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(0.5 * torch.randn(p.shape, generator=gen, dtype=torch.float64))

    def forward(self, x):
        self.sizes.append(int(x.shape[0]))
        return self.out(torch.tanh(self.lin(x)))


def _run(legacy):
    m = _Model()
    r = MF.train_best(m, _Target(), 1, data_seed=5, n_train=64, n_test=N_TEST, epochs=60, lr=1e-2,
                      check_every=10, legacy_stop_on_test=legacy)
    return m, r


def test_default_never_selects_on_test():
    m, r = _run(False)
    assert m.sizes.count(N_TEST) == 1          # test data evaluated once, after the selection
    assert r["select_on"] == "validation" and "rmse_val" in r


def test_legacy_selects_on_test():
    m, r = _run(True)
    assert m.sizes.count(N_TEST) > 1
    assert "rmse_val" not in r


def test_published_configs_keep_the_legacy_flag():
    for e in ("multidim-ceiling", "identity-cost-depth", "structure-classes"):
        cfg = yaml.safe_load((ROOT / "experiments" / e / "config.yaml").read_text(encoding="utf-8"))
        assert cfg["task_params"]["legacy_stop_on_test"] is True, e
        assert "Future runs" in (ROOT / "experiments" / e / "PROTOCOL.md").read_text(encoding="utf-8")
