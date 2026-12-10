"""AR-7: minimal_kan_bench uses only the public API of minimal_kan; the public accessors work."""
import re
from pathlib import Path

import torch

import minimal_kan_bench
from minimal_kan import baselines as BL
from minimal_kan import nn as N
from minimal_kan.basis import MinimalSplineBasis, Poly, Trig
from minimal_kan.fit import make_reparam

PKG = Path(minimal_kan_bench.__file__).resolve().parent
PRIVATE = re.compile(r"\._where\b|\._meta\b|\._lam\(|\._static\b|_tau%d|_tau\{|minimal_kan(\.\w+)*\._\w+")


def test_bench_uses_no_private_library_names():
    bad = []
    for f in PKG.rglob("*.py"):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if PRIVATE.search(code) and "``" not in code:
                bad.append(f"{f.relative_to(PKG)}:{i}: {line.strip()}")
    assert not bad, "private minimal_kan access in minimal_kan_bench:\n" + "\n".join(bad)
    assert not (PKG / "common" / "_lib_internals.py").exists()


def _layer(param="coef"):
    torch.manual_seed(0)
    return N.KANLayer(2, 3, N.EdgeSpec(Trig(2.0), n=6, a=-1.0, b=1.0, param=param))


def test_edge_slot_and_edge_slots():
    lay = _layer()
    slots = dict(lay.edge_slots())
    assert set(slots) == {(q, p) for q in range(3) for p in range(2)}
    for (q, p), (g, r) in slots.items():
        assert lay.edge_slot(q, p) == (g, r)
        assert lay.params[g][r].shape[-1] == lay.edge_basis(q, p).n_basis


def test_edge_basis_and_group_basis():
    lay = _layer()
    g, _ = lay.edge_slot(1, 0)
    assert lay.edge_basis(1, 0) is lay.group_basis(g) is lay.basis_of(1, 0)


def test_group_tau():
    lay = _layer("nodal")
    g, _ = lay.edge_slot(0, 1)
    assert torch.equal(lay.group_tau(g), lay.nodal_points(0, 1))
    assert lay.group_tau(g).numel() > 0


def test_generating_lam():
    gen = make_reparam("T", 2.0, 0.25)
    assert torch.allclose(gen.lam(), gen.gamma)
    assert abs(float(gen.lam().detach()) - 2.0) < 1e-12


def test_basis_is_static():
    assert MinimalSplineBasis.uniform(4, 0.0, 1.0, Poly()).is_static is True
    gen = make_reparam("T", 2.0, 0.25)
    assert MinimalSplineBasis.uniform(4, 0.0, 1.0, gen, check=False).is_static is False


def test_local_fused_public():
    assert "local_fused" in BL.__all__
    x = torch.tensor([[0.1, -0.3]], dtype=torch.float64)
    coef = torch.arange(2 * 2 * 4, dtype=torch.float64).view(2, 2, 4)
    idx = torch.tensor([[[0, 1], [2, 3]]])
    vals = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float64)
    y = BL.local_fused(x, coef, lambda x_, need_d: (vals, None, idx))
    ref = torch.einsum("qpk,pk->q", coef, torch.tensor([[1.0, 2.0, 0, 0], [0, 0, 3.0, 4.0]],
                                                        dtype=torch.float64))
    assert torch.allclose(y[0], ref)
