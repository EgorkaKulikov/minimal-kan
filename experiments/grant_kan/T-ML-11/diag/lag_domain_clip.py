#!/usr/bin/env python3
"""Fraction of standardised lag inputs outside the lag-edge domain [-6, 6].

TSLib ETT split (Dataset_ETT_hour / Dataset_ETT_minute): borders 12/4/4 months,
StandardScaler fitted on train only, features M (all 7 channels). The domain is
justified on train/val only (T-ML-11-p6); the test fraction is printed as a fact.
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DS = os.path.join(ROOT, "third_party", "Time-Series-Library", "dataset", "ETT-small")
A, B = -6.0, 6.0
out = {}
for name, per_day, seq in (("ETTh1", 24, 96), ("ETTm1", 96, 96)):
    df = pd.read_csv(os.path.join(DS, name + ".csv"))
    x = df.iloc[:, 1:].to_numpy(float)
    m = 30 * per_day
    b1 = [0, 12 * m - seq, 12 * m + 4 * m - seq]
    b2 = [12 * m, 12 * m + 4 * m, 12 * m + 8 * m]
    mu, sd = x[b1[0]:b2[0]].mean(0), x[b1[0]:b2[0]].std(0)
    z = (x - mu) / sd
    rec = {}
    for i, part in enumerate(("train", "val", "test")):
        zz = z[b1[i]:b2[i]]
        rec[part] = dict(max_abs=float(np.abs(zz).max()),
                         frac_clipped=float(((zz < A) | (zz > B)).mean()))
    out[name] = rec
print(json.dumps(out, indent=1))
os.makedirs(os.path.join(HERE, "..", "raw"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "..", "raw", "lag_domain_clip.json"), "w"), indent=1)
