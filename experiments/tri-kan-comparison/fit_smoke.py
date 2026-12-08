"""Technical fixtures only: matrices, threshold branches and held-out guards."""
from types import SimpleNamespace
from unittest.mock import patch

import fit_gate as gate
import fit_metrics as metrics
import fit_model as model


def rejection(action, message):
    try:
        action()
    except ValueError as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f'expected refusal: {message}')


def guard_checks():
    # Import with the same module name when run_fit is the CLI (__main__).
    import run_fit as cli
    identity = {'fixture': True}
    review = dict(schema=gate.SCHEMA, stage='select', verdict='GO', profile='primary',
                  identity=identity, reviewer='fixture-select')
    payload = b'not a real scientific selection'
    runner = SimpleNamespace(stage='test', profile='primary', approval=None,
                             approval_sha256='fixture', selection=None)
    records = dict(reviewer='fixture-select', groups=[dict(tri_budget=dict(flagged=True))])
    with patch.object(gate, 'read', return_value=(review, b'')), \
         patch.object(gate, 'verified_selection', side_effect=AssertionError('selection was opened')):
        rejection(lambda: cli.authorize(runner, identity), 'separate GO')
    review.update(stage='test', reviewer='fixture-test', selection_sha256='wrong')
    with patch.object(gate, 'read', return_value=(review, b'')), \
         patch.object(gate, 'verified_selection', return_value=(records,payload)):
        rejection(lambda: cli.authorize(runner, identity), 'selection digest')
        review['selection_sha256'] = gate.prov.sha(payload)
        rejection(lambda: cli.authorize(runner, identity), 'budget disposition')
        review.update(budget_decision='bounded-comparison', budget_reason='fixture')
        review['reviewer'] = 'fixture-select'
        rejection(lambda: cli.authorize(runner, identity), 'differ')
        review['reviewer'] = 'fixture-test'
        assert cli.authorize(runner, identity)[2] is records
    # Exercise the actual select loop with sentinels in place of the scientific
    # sampler, labels and fit. A test partition request raises immediately.
    def sample(seed, split):
        assert split in (0,1), 'select requested held-out points'
        return split
    fake = SimpleNamespace(SEEDS=(0,), sample=sample, target=lambda x,*_:x,
                           fit=lambda _,m,x,y,v,z:{'fixture': ({'m':m},v)})
    rows, arrays = cli.select(fake, None, [('balanced',1.,16)], {1.:1.})
    assert len(rows) == 1 and not any(key.startswith('test_') for key in arrays)


def metric_checks():
    np = model.np
    ks = model.KS
    cells = model.groups('primary')
    rows = []
    for scale,k,m in cells:
        for seed in model.SEEDS:
            for tag in model.METHODS:
                value = .7 if tag == 'ms' and (scale == 'original' or k >= 1) else .95 if tag == 'ms' else 1.
                rows.append(dict(scale=scale,k=k,m=m,seed=seed,method=tag,test=value))
    g = metrics.summarize(rows, cells, model.SEEDS, model.METHODS, 'test')
    assert metrics.effect(g,ks)['passes']
    next(r for r in g if (r['scale'],r['k']) == ('balanced',1.))['paired']['tri297']['wins'] = 7
    assert not metrics.effect(g,ks)['passes']
    assert metrics.paired(np.full(10,.9),np.ones(10))['wins'] == 10
    assert metrics.compactness(g,ks,model.METHODS,'primary') is None
    wide = [dict(scale='balanced',k=k,m=m,rmse={tag:dict(median=5e-5 if m>=24 else 2e-3)
            for tag in model.METHODS}) for k in ks for m in model.WIDTHS]
    out = metrics.compactness(wide,ks,model.METHODS,'full')
    assert out['1.0']['0.0001']['tri297'] == 48 and out['1.0']['1e-05']['tri297'] is None


def run(tri):
    guard_checks()
    metric_checks()
    np = model.np
    r = np.random.default_rng(701)
    t = np.linspace(-1, 1, 512, endpoint=False) + 1/512
    x = np.column_stack((t,r.permutation(t)))
    for m in model.WIDTHS:
        state = model.q.model_at_width(tri, m)
        lo, hi = state.min_frequency, state._frequency_upper_bound()
        model.q.set_frequency(state, lo + model.q.torch.tensor([.25,.5])*(hi-lo))
        for a in (model.q.design(state, x).detach().numpy(), np.column_stack([
                model.C.basis(x[:,j],m,('B2',())) for j in range(2)])):
            assert a.shape == (512,2*m) and np.linalg.matrix_rank(a) == 2*m-1
    print('PASS technical smoke: paired criteria, compactness, holdout guards and design ranks; no target fit')
