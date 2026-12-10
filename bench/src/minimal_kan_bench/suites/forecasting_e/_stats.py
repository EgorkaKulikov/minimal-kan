"""Descriptive summaries of the T-ML-11 dataset–horizon comparisons."""
from statistics import median


def describe_ratios(r):
    """Count observed directions and report the median rival/A error ratio."""
    return dict(outcome=None, p=None, pos=sum(x > 1 for x in r), neg=sum(x < 1 for x in r),
                n=len(r), median_r=median(r), ci=None, ci_cov=None)


def rel_change(e_rival, e_a):
    """X: median over cells of (E_rival - E_A)/E_rival, with IQR."""
    d = sorted((er - ea) / er for er, ea in zip(e_rival, e_a))
    n = len(d)

    def q(t):
        pos = t * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return d[lo] + (d[hi] - d[lo]) * (pos - lo)
    return dict(median=median(d), q1=q(0.25), q3=q(0.75))
