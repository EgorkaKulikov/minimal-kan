"""Local minimal splines for a generating vector of length m+1."""
import math

import torch


def polynomial_values(x, t, k, m, deriv):
    """Cox-de Boor and its derivative recurrence on the current span."""
    values = torch.ones_like(t)[..., None]
    for degree in range(1, m + 1):
        i = k[..., None] + torch.arange(m - degree, m)
        left, right = x[i], x[i + degree]
        scaled = values / (right - left)
        if degree > m - deriv:
            a, b = -degree * scaled, degree * scaled
        else:
            a, b = (right - t[..., None]) * scaled, (t[..., None] - left) * scaled
        values = torch.cat((a[..., :1], a[..., 1:] + b[..., :-1], b[..., -1:]), -1)
    return values


def polynomial_chain(x, m):
    """Polar forms of monomials in the frame centred at each left endpoint."""
    c = x[m - 1:-m]
    knots = x.unfold(0, m, 1).unfold(0, m + 1, 1).transpose(-1, -2)
    e = [torch.ones_like(knots[..., 0])]
    for u in (knots - c[:, None, None]).unbind(-1):
        e = [e[0]] + [a + u * b for a, b in zip(e[1:], e)] + [u * e[-1]]
    return torch.stack([v / math.comb(m, r) for r, v in enumerate(e)], -1), c


def general_chain(gen, x):
    """Normalized chain via the annihilators of consecutive knot jets."""
    m = gen.order
    jets = torch.stack([gen.phi(x, d) for d in range(m)], -2)
    if jets.shape != (len(x), m, m + 1):
        raise ValueError("phi must return order + 1 components per point")
    # Each cofactor vector annihilates derivatives 0..m-1 at its knot.
    normals = torch.stack([
        (-1) ** i * torch.linalg.det(torch.cat((jets[..., :i], jets[..., i + 1:]), -1))
        for i in range(m + 1)
    ], -1)
    blocks = normals.unfold(0, m, 1).transpose(-1, -2)
    # First coordinate one gives partition of unity. Solve the remaining
    # m equations instead of dividing two potentially tiny determinants.
    tail = torch.linalg.solve(blocks[..., 1:], -blocks[..., :1]).squeeze(-1)
    chain = torch.cat((torch.ones_like(tail[:, :1]), tail), -1)
    return chain.unfold(0, m + 1, 1).transpose(-1, -2), normals


def general_values(gen, x, t, k, deriv):
    """Makarov (5.13), accumulating the two triangular expansions by substitution."""
    m = gen.order
    chain, normals = general_chain(gen, x)
    phi = gen.phi(t, deriv)

    def expand(start, step, count):
        # d_i annihilates a_{i-m}, ..., a_{i-1}. At each step just
        # one new coefficient survives after subtracting previous terms.
        residual = phi
        values = []
        for r in range(count):
            d = normals[k + m - 1 + start + step * r]
            a = chain[k, m - r if step < 0 else r]
            value = (d * residual).sum(-1) / (d * a).sum(-1)
            values.append(value)
            residual = residual - value[..., None] * a
        return values

    right = expand(0, -1, m // 2 + 1)
    left = expand(1, 1, m - m // 2)
    return torch.stack(left + right[::-1], -1)
