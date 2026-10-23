"""Масштабированные функции экспоненциальных интеграторов.

E_k(z, s) = exp(-s) * phi_k(z),  phi_0(z) = e^z,
phi_1(z) = (e^z - 1)/z,  phi_2(z) = (e^z - 1 - z)/z^2,  phi_k(0) = 1/k!.

z -- вещественный или комплексный тензор, s -- вещественный тензор
(масштаб интервала, s >= Re z на рабочем отрезке => нет переполнения).
При |z| < _THR -- ряд phi_k(z) = sum_m z^m/(m+k)!, иначе явная формула.
Ветви разведены "безопасной подстановкой", чтобы autograd не получал nan
из неиспользуемой ветви (типовой приём torch.where).

Спецификация: `docs/kan2/algorithms/algorithm-spec.md` §2. Библиотечный код.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

__all__ = ["ephi"]

_THR = 1.0
_NTERMS = 26


def _series(k: int, z: Tensor) -> Tensor:
    # Горнер для sum_{m=0}^{M-1} z^m/(m+k)!
    acc = torch.full_like(z, 1.0 / math.factorial(_NTERMS - 1 + k))
    for m in range(_NTERMS - 2, -1, -1):
        acc = acc * z + 1.0 / math.factorial(m + k)
    return acc


def ephi(k: int, z: Tensor, s: Tensor) -> Tensor:
    """exp(-s) * phi_k(z) для k in {0,1,2}; форма -- по broadcasting(z, s)."""
    if k == 0:
        return torch.exp(z - s)
    is_c = torch.is_complex(z)
    small = z.abs() < _THR
    one = torch.ones_like(z)
    zero = torch.zeros_like(z)
    z_ser = torch.where(small, z, zero)
    z_dir = torch.where(small, one, z)
    es = torch.exp(-s)
    if is_c:
        es = es.to(z.dtype)
        s_c = s.to(z.dtype)
    else:
        s_c = s
    ser = es * _series(k, z_ser)
    ez = torch.exp(z_dir - s_c)
    if k == 1:
        dirv = (ez - es) / z_dir
    elif k == 2:
        dirv = (ez - es * (1.0 + z_dir)) / (z_dir * z_dir)
    else:
        raise ValueError("k must be 0, 1 or 2")
    return torch.where(small, ser, dirv)
