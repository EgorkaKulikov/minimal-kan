"""Single-thread epoch timings for the T-ML-10 budget: every (method, architecture, P) of the
protocol, configuration 0 of each grid, 200 epochs after 20 warm-up epochs.
Writes ../raw/epoch_timings.json. Run alone on an idle machine for numbers that go to text."""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "src")))

import torch  # noqa: E402

from grant_bench import methods, targets10, train  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
REP = {"[1, 1]": "a1", "[2, 1]": "a5", "[2, 5, 1]": "comp2d_harm"}
out = []
for arch, name in REP.items():
    w = targets10.ARCH[name]
    d = train.make_data(name)
    for P in targets10.P_GRID[arch]:
        for m in methods.METHODS:
            cfgs = [c for c in methods.grids(w)[m] if methods.budget_size(m, c, w, P)]
            if not cfgs:
                out.append({"method": m, "arch": arch, "P": P, "ms_per_epoch": 0.0,
                            "note": "infeasible"})
                continue
            cfg = cfgs[0]
            size = methods.budget_size(m, cfg, w, P)[0]
            torch.manual_seed(0)
            model = methods.build(m, cfg, w, size)
            opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            best = train._Best(model)
            for ep in range(220):
                if ep == 20:
                    t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss = torch.mean((model(d["x_tr"]) - d["y_tr"]) ** 2)
                lv = float(loss.detach())
                if lv < best.loss:
                    best.update(lv, ep)
                loss.backward()
                opt.step()
            msv = (time.perf_counter() - t0) / 200 * 1e3
            out.append({"method": m, "arch": arch, "P": P, "size": size, "ms_per_epoch": msv})
            print(out[-1], flush=True)
json.dump({"load_avg": os.getloadavg(), "rows": out},
          open(os.path.join(HERE, "..", "raw", "epoch_timings_meta.json"), "w"), indent=1)
json.dump(out, open(os.path.join(HERE, "..", "raw", "epoch_timings.json"), "w"), indent=1)
