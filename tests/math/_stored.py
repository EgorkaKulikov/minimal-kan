"""Comparison of recomputed report lines with the stored outputs in tests/math/data.

A former proof script printed lines such as ``B u n=10:cond=1.8e+01,w=12``. The tests rebuild the same
lines and compare them token by token: integers exactly, printed floats within one unit of the last
printed digit; values below ``floor`` on both sides (rounding noise such as ``|AL-I|=7.2e-16``) are
accepted as equal.
"""
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'data'
_NUM = re.compile(r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?')


def stored_lines(name, start=None, stop=None):
    """Lines of data/<name>; if ``start`` is given, the lines after the first line starting with it
    up to (excluding) the next line starting with ``stop``."""
    lines = (DATA / name).read_text(encoding='utf-8').splitlines()
    if start is None:
        return lines
    i = next(k for k, s in enumerate(lines) if s.startswith(start))
    out = []
    for s in lines[i + 1:]:
        if stop is not None and s.startswith(stop):
            break
        out.append(s)
    return out


def _ulp(tok):
    m, _, e = tok.lower().partition('e')
    d = len(m.split('.')[1]) if '.' in m else None
    if d is None:
        return 0.0
    return 10.0 ** (-d) * 10.0 ** (int(e) if e else 0)


def same_line(got, ref, floor=1e-11, slack=1.0):
    """True if ``got`` and ``ref`` have the same text skeleton and matching numbers."""
    if _NUM.sub('#', got) != _NUM.sub('#', ref):
        return False
    for g, r in zip(_NUM.findall(got), _NUM.findall(ref)):
        a, b = float(g), float(r)
        if abs(a) < floor and abs(b) < floor:
            continue
        if abs(a - b) > slack * _ulp(r) + 1e-300:
            return False
    return True


def assert_lines(got, ref, **kw):
    assert len(got) == len(ref), (len(got), len(ref))
    bad = [(g, r) for g, r in zip(got, ref) if not same_line(g, r, **kw)]
    assert not bad, '\n'.join(f'got: {g}\nref: {r}' for g, r in bad[:5])
