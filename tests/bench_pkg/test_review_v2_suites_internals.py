"""AR-7: private parts of minimal_kan are touched only by common/_lib_internals.py, and its accessors work."""
import re
from pathlib import Path

import torch

import minimal_kan_bench
from minimal_kan import nn as N
from minimal_kan.basis import Trig
from minimal_kan_bench.common import _lib_internals as LI

PKG = Path(minimal_kan_bench.__file__).resolve().parent
PRIVATE = re.compile(r"\._where\b|\._meta\b|\._lam\(|\._static\b|_tau%d|minimal_kan(\.\w+)*\._\w+")


def test_private_library_access_only_in_adapter():
    bad = []
    for f in PKG.rglob("*.py"):
        if f.name == "_lib_internals.py":
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if PRIVATE.search(code) and "``" not in code:
                bad.append(f"{f.relative_to(PKG)}:{i}: {line.strip()}")
    assert not bad, "private minimal_kan access outside common/_lib_internals.py:\n" + "\n".join(bad)


def test_adapter_accessors_on_a_real_layer():
    torch.manual_seed(0)
    spec = N.EdgeSpec(Trig(2.0), n=6, a=-1.0, b=1.0, param="coef")
    lay = N.KANLayer(2, 3, spec)
    slots = dict(LI.edge_slots(lay))
    assert set(slots) == {(q, p) for q in range(3) for p in range(2)}
    g, r = LI.edge_slot(lay, 1, 0)
    assert (g, r) == slots[(1, 0)]
    assert LI.edge_basis(lay, 1, 0) is LI.group_basis(lay, g)
    assert lay.params[g][r].shape[-1] > 0
    assert callable(LI.local_fused)
