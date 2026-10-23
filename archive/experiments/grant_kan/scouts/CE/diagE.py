# -*- coding: utf-8 -*-
import sys, os, math, torch
sys.argv_saved = sys.argv[:]
import scoutE_train as S
torch.set_num_threads(1)
P = int(sys.argv_saved[1]); lr = float(sys.argv_saved[2])
t = S.T.get("add2d_harm_exp")
g = torch.Generator().manual_seed(101)
X = 2 * torch.rand(1024 + 4096, 2, generator=g, dtype=S.DT) - 1
Y = torch.as_tensor(t(X.numpy()), dtype=S.DT)[:, None]
torch.manual_seed(1)
m = S.build("ms", [2, 5, 1], P)
opt = torch.optim.Adam(m.parameters(), lr=lr)
for s in range(500):
    opt.zero_grad(); loss = ((m(X[:1024]) - Y[:1024]) ** 2).mean(); loss.backward(); opt.step()
    if s in (0, 50, 499):
        m.reset_clip_stats()
        with torch.no_grad():
            h = m.layers[0](X[:1024])
            m(X[:1024])
        print(s, float(loss), "hidden range", float(h.min()), float(h.max()), "clip", m.clip_fractions(), flush=True)
