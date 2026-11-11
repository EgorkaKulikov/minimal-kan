# Results of rbf-width-and-damped-harmonic

analysis.json and tables/ produced by `mkbench analyse experiments/rbf-width-and-damped-harmonic` on the stored runs of
EX1 (`EX1-all.json`: 13 pairs, 425 RBF-w records, 52 censored cells) and EX2 = EC5 (`EX2-lsq.json`: 14 LSQ records;
`EX2-EX2_train_s*.json`: 110 training records), read in place, with the stored EC1 run, EX2t step times and EX3 result
as read-only inputs. tables/EX-summary.txt is byte-identical to the stored `experiments/kan2/raw/EX-summary.txt`.
analysis.json adds: EX1 counts in the order of new-kan2 tab:C-params (RBF-w column), c* grid-edge counts, the
control RBF c=1; EX2 column counts, EC4 recommendation, H-EC5, and the numbers of tab:C-damped (median E of theta-hat_n
and B, median steps to the pairwise tau, stored Adam step times).
