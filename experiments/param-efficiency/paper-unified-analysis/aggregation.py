"""Method-independent descriptive comparison; no fits or training imports."""
import bisect
import math
import statistics

GRID = (8,12,16,24,32,48,64,96,128,192,256,384,512,768,1024,1536)

def interval(v, grid=GRID):
    return bisect.bisect_left(grid, v - 1e-9 * abs(v))

def median_bounds(items, cap):
    # A censored observation denotes an unknown value >= cap, not +inf itself.
    lows = [cap if x.censored else x.value for x in items]
    highs = [math.inf if x.censored else x.value for x in items]
    return statistics.median(lows), statistics.median(highs)

def compare(ours, base, cap=1536, grid=GRID):
    mp = statistics.median(x.value for x in ours)
    mb = statistics.median(x.value for x in base)
    pc, bc = math.isinf(mp), math.isinf(mb)
    row = dict(ours_median=mp, base_median=mb)
    if pc and bc:
        return dict(row, outcome='X', reason='both_censored', lower=None, upper=None)
    # Missing computations are not demonstrated hard-cap failures, on either side.
    if ((pc and any(x.censored and x.has_fail for x in ours)) or
        (bc and any(x.censored and x.has_fail for x in base))):
        return dict(row, outcome='X', reason='censored_with_missing', lower=None, upper=None)
    if bc:
        lo = median_bounds(base, cap)[0] / mp
        # No fabricated win when a censored median has an inconclusive lower bound.
        win = lo >= 1
        return dict(row, outcome='W' if win else 'X', reason='base_censored' if win else 'ambiguous_censor_bound', lower=lo, upper=math.inf)
    if pc:
        hi = mb / median_bounds(ours, cap)[0]
        loss = hi <= 1
        return dict(row, outcome='L' if loss else 'X', reason='ours_censored' if loss else 'ambiguous_censor_bound', lower=0., upper=hi)
    rho = mb / mp
    outcome = 'T' if interval(mp, grid) == interval(mb, grid) else ('W' if rho > 1 else 'L' if rho < 1 else 'T')
    return dict(row, outcome=outcome, reason='finite', lower=rho, upper=rho)

def best_polynomial(cells):
    # An X outcome may retain a scientifically admissible censored interval.
    # Exclude only absent/failed comparisons with no interval, not uncertain signs.
    valid = [(name, row) for name, row in cells.items()
             if row.get('lower') is not None and row.get('upper') is not None]
    if not valid:
        return dict(outcome='X', reason='no_eligible_polynomial', lower=None, upper=None)
    # Exact minimum only when one candidate's interval is below every other.
    winner = next(((name,row) for name,row in valid if all(row['upper'] <= other['lower'] for n,other in valid if n != name)), None)
    if winner is None:
        return dict(outcome='X', reason='ambiguous_best_polynomial',
                    lower=min(row['lower'] for _, row in valid),
                    upper=min(row['upper'] for _, row in valid))
    return dict(winner[1], selected=winner[0])

def summary(cells):
    valid = [r for r in cells if r['outcome'] != 'X']
    out = {k:sum(r['outcome']==k for r in cells) for k in ('W','L','T','X')}
    out['n'] = len(valid)
    if not valid:
        return dict(out, median_lower=None, median_upper=None, median_status='undefined')
    lo = statistics.median(r['lower'] for r in valid)
    hi = statistics.median(r['upper'] for r in valid)
    kind = 'exact' if lo == hi else 'lower_bound' if math.isinf(hi) else 'interval'
    return dict(out, median_lower=lo, median_upper=hi, median_status=kind)
