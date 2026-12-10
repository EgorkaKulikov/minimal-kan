"""Golden fixtures of two former model implementations (phase 5 S2), made while the former code still exists.

* ``tml13_models``: the former T-ML-13 models (experiments/paper-ml/T-ML-13/t13select.model_factory) for the
  arms of two stored selection states (cells a1-251 [2,5,1] K=12, s_mid-edge [1,1] K=25), seed 3: parameters
  and outputs on 300 points x ~ U(-1.3, 1.3) (numpy default_rng(0));
* ``tml11_calendar``: the former CalendarKAN (src/minimal_kan/bench/calendar_kan.py) for freq h/t and arms
  A-D, seed 1: parameter count, lag coefficients and base weights, the output on fixed inputs (Generator(5))
  and the gradients of mean(y^2) for the lag (and calendar) coefficients.

The tests (test_continual_drift.py::test_models_match_former, test_forecasting_calendar_edges.py::
test_model_matches_former_core_model) build the new models with the same seeds and inputs and compare with
these values at the tolerances they had against the former code.  Runs only at the commit recorded in the JSON
files (later commits no longer contain the former modules). In that checkout, run
``python tests/bench_pkg/data/golden/make_golden_models.py``.
"""
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
warnings.simplefilter("ignore")


def save(name, source, arrays, values):
    np.savez_compressed(OUT / f"{name}.npz", **{k: np.asarray(v) for k, v in arrays.items()})
    meta = {"generated_at_commit": COMMIT, "source": source, "torch": torch.__version__, "numpy": np.__version__,
            "values": values}
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(f"{name}: {len(arrays)} arrays, {len(values)} values")


def gen_tml13():
    old_dir = ROOT / "experiments" / "paper-ml" / "T-ML-13"
    sys.path.insert(0, str(old_dir))
    import t13select as OS
    sys.path.pop(0)
    A, V = {}, {}
    for cell, w, K in (("a1-251", [2, 5, 1], 12), ("s_mid-edge", [1, 1], 25)):
        st = json.loads((old_dir / "raw" / f"full_{cell}_state.json").read_text())
        V[f"{cell}/arms"] = sorted(st["spaces_used"])
        x = torch.as_tensor(np.random.default_rng(0).uniform(-1.3, 1.3, size=(300, w[0])))
        A[f"{cell}/x"] = x.numpy()
        for arm, cfg in st["spaces_used"].items():
            meth = "phi_hat" if arm == "ms_oracle" else arm
            torch.manual_seed(3)
            mo = OS.model_factory(meth, cfg, w, K)()
            ps = [p.detach().numpy().copy() for p in mo.parameters()]
            V[f"{cell}/{arm}/n_params"] = len(ps)
            for i, p in enumerate(ps):
                A[f"{cell}/{arm}/p{i}"] = p
            with torch.no_grad():
                A[f"{cell}/{arm}/y"] = mo(x).numpy()
    save("tml13_models", "experiments/paper-ml/T-ML-13/t13select.model_factory", A, V)


def gen_tml11():
    sys.path.insert(0, str(ROOT / "src" / "minimal_kan" / "bench"))
    from calendar_kan import CalendarKAN as Former
    sys.path.pop(0)
    A, V = {}, {}
    for freq in ("h", "t"):
        for arm in ("A", "B", "C", "D"):
            k = f"{freq}/{arm}"
            torch.manual_seed(1)
            old = Former(96, 96, freq, arm, 48)
            V[f"{k}/n_par"] = sum(p.numel() for p in old.parameters() if p.requires_grad)
            V[f"{k}/n_names"] = len(old.names)
            V[f"{k}/has_cal"] = old.cal is not None
            A[f"{k}/lag_coef"] = old.lag.coef.detach().numpy().copy()
            A[f"{k}/lag_w_base"] = old.lag.w_base.detach().numpy().copy()
            g = torch.Generator().manual_seed(5)
            x = torch.randn(16, 96, 7, generator=g) * 2
            xm = torch.rand(16, 144, len(old.names), generator=g) - 0.5
            y = old(x, None, None, xm)
            A[f"{k}/y"] = y.detach().numpy().copy()
            y.pow(2).mean().backward()
            A[f"{k}/lag_coef_grad"] = old.lag.coef.grad.numpy().copy()
            if old.cal is not None:
                A[f"{k}/cal_coef_grad"] = old.cal.coef.grad.numpy().copy()
    save("tml11_calendar", "src/minimal_kan/bench/calendar_kan.CalendarKAN", A, V)


if __name__ == "__main__":
    gen_tml13()
    gen_tml11()
