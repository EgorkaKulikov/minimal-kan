"""Fixed target definitions and seed schedule; no fitting or test-based choices."""
import numpy as np

TARGETS = {
    "ridge_mix": "log(1+(x+0.4*y)^2)+0.7*atan(1.5*(y-0.3*x+0.2*x^2))",
    "rational_product": "1/((1+x^2)*(1+2*y^2))",
    "localized": "exp(-5*(x+0.45)^2-2*(y-0.3-0.5*x)^2)-0.65*exp(-3*(x-0.4)^2-8*(y+0.35+0.25*x)^2)",
    "cross_chirp": "sin(3*x*y+0.7*x^2-0.4*y)+0.3*cos(2*y+x)",
}
ORDER = tuple(TARGETS)
OLD_SEEDS = tuple(range(440001, 440011)) + tuple(range(441001, 441011))


def target(points, regime):
    x, y = np.asarray(points, dtype=np.float64).T
    if regime == "ridge_mix":
        return np.log1p((x + 0.4*y)**2) + 0.7*np.arctan(1.5*(y - 0.3*x + 0.2*x*x))
    if regime == "rational_product":
        return 1/((1+x*x)*(1+2*y*y))
    if regime == "localized":
        return np.exp(-5*(x+0.45)**2-2*(y-0.3-0.5*x)**2)-0.65*np.exp(-3*(x-0.4)**2-8*(y+0.35+0.25*x)**2)
    if regime == "cross_chirp":
        return np.sin(3*x*y+0.7*x*x-0.4*y)+0.3*np.cos(2*y+x)
    raise ValueError(regime)


def jobs(series):
    if series == "pilot":
        return [(name, 510001 + 1000*i) for i, name in enumerate(ORDER)]
    if series == "confirm":
        return [(name, 520001 + 1000*i + j) for i, name in enumerate(ORDER) for j in range(10)]
    raise ValueError(series)


SEEDS = [s for series in ("pilot", "confirm") for _, s in jobs(series)]
assert len(set(s+d for s in (*OLD_SEEDS, *SEEDS) for d in (0, 100, 200))) == 3*(len(OLD_SEEDS)+len(SEEDS))
