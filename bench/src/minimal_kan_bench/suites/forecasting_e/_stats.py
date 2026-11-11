"""T-ML-11 statistics (former experiments/paper-ml/T-ML-11/stats11.py, verbatim): the common outcome rule (protocol README r4 of the author's working protocols, not published) as
declared for T-ML-11 (T-ML-11-p2.md, H11; T-ML-11-p6.md, seeds 1-10).

Cell = (dataset, H); cell value = median over seeds; r = E_rival / E_A
(> 1 favours A). Two-sided sign test over cells; Holm over the two primary
comparisons (A vs B, A vs C); equivalence = median r and its two-sided
>= 95 % sign-method CI inside [0.8, 1.25]; everything else 'not established'.
Secondary comparisons (A vs D, A vs baselines): p without correction.
"""
from math import comb
from statistics import median

BAND = (0.8, 1.25)
ALPHA = 0.05


def sign_test_p(r):
    """Two-sided exact sign test p for H0: P(r > 1) = 1/2; ties (r == 1) dropped."""
    pos = sum(1 for x in r if x > 1)
    neg = sum(1 for x in r if x < 1)
    n = pos + neg
    if n == 0:
        return 1.0, pos, neg
    k = min(pos, neg)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p), pos, neg


def median_ci(r, level=0.95):
    """Two-sided distribution-free CI for the median (sign method),
    coverage >= level: [x_(k), x_(n-k+1)] with the largest admissible k."""
    x = sorted(r)
    n = len(x)
    best = (x[0], x[-1], 1 - 2 * 0.5 ** n)
    for k in range(1, n // 2 + 1):
        cov = 1 - 2 * sum(comb(n, i) for i in range(k)) / 2 ** n
        if cov >= level:
            best = (x[k - 1], x[n - k], cov)
        else:
            break
    return best


def holm(pvals, alpha=ALPHA):
    """Holm step-down; list of booleans 'rejected' in input order."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    rej = [False] * m
    for step, i in enumerate(order):
        if pvals[i] < alpha / (m - step):
            rej[i] = True
        else:
            break
    return rej


def outcome(r, rejected):
    """Outcome by the common rule given the (possibly corrected) decision."""
    p, pos, neg = sign_test_p(r)
    lo, hi, cov = median_ci(r)
    if rejected:
        res = "win" if pos > neg else "loss"
    elif BAND[0] <= lo and hi <= BAND[1]:
        res = "equivalence"
    else:
        res = "not established"
    return dict(outcome=res, p=p, pos=pos, neg=neg, n=len(r),
                median_r=median(r), ci=(lo, hi), ci_cov=cov)


def compare_primary(rAB, rAC):
    """Primary comparisons A vs B and A vs C, Holm over the two."""
    pAB = sign_test_p(rAB)[0]
    pAC = sign_test_p(rAC)[0]
    rej = holm([pAB, pAC])
    return outcome(rAB, rej[0]), outcome(rAC, rej[1])


def compare_secondary(r):
    """Secondary comparison: uncorrected p; wording 'secondary observation'."""
    return outcome(r, sign_test_p(r)[0] < ALPHA)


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
