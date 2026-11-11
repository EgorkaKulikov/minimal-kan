# Results of coefficients-to-tolerance

analysis.json and tables/ produced by `mkbench analyse experiments/coefficients-to-tolerance` on the stored run
of EC1 (`experiments/kan2/raw/EC1-all.json`: 90 pairs, 1636 level records + 244 dense-n records), read in place.
tables/EC1-summary.txt is byte-identical to the stored `experiments/kan2/raw/EC1-summary.txt` (the forecast
block reads the p4 §6 table from analysis.yaml instead of the archived plan). analysis.json adds the H-EC1
counts and verdict and the fragile cell (ET:0.5,3 spec+0.05 vs B, E@1e-4) with E(N) at N = 22…26.
