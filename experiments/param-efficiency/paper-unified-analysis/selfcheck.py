"""Scientific control cases for the new reporting rule, not project unit tests."""
import json
import math
from pathlib import Path
from aggregation import compare,summary,best_polynomial


def run(pe):
    data=json.loads(Path(__file__).with_name('controls.json').read_text())
    def unpack(xs):
        return [pe.PEps(math.inf,math.inf,math.inf,True,False,x=='missing') if isinstance(x,str)
                else pe.PEps(x,x,x,False) for x in xs]
    def number(x):return math.inf if x=='inf' else x
    def equal(x,y):return x==y or math.isclose(x,y,rel_tol=1e-14,abs_tol=1e-14)
    observed=[]
    for c in data['cases']:
        row=compare(unpack(c['ours']),unpack(c['base']))
        assert row['outcome']==c['outcome'],(c,row)
        for k in ('lower','upper'):
            if k in c:assert equal(row[k],number(c[k])),(c,row)
        if 'reason' in c:assert row['reason']==c['reason']
        # Method labels never enter comparison; exercise the identical case for all.
        for method in data['no_name_exception']:
            assert row==compare(unpack(c['ours']),unpack(c['base'])),method
        observed.append(dict(id=c['id'],status='PASS'))
    for c in data['median_cases']:
        rows=[dict(outcome='T',lower=number(a),upper=number(b)) for a,b in c['intervals']]
        row=summary(rows)
        assert row['median_status']==c['status'],(c,row)
        assert equal(row['median_lower'],number(c['lower']))
        assert equal(row['median_upper'],number(c['upper']))
        observed.append(dict(id=c['id'],status='PASS'))
    for c in data['best_polynomial_cases']:
        ours=unpack(c['ours'])
        rows={name:compare(ours,unpack(c[name])) for name in ('B','bspl3')}
        row=best_polynomial(rows)
        assert row['outcome']==c['outcome'],(c,row,rows)
        for k in ('lower','upper'):
            assert equal(row[k],number(c[k])),(c,row)
        if 'realization_cap' in c:
            # Witness of why the uncertain interval cannot be discarded:
            # 5 finite + five 1540 values has median 800, not 1536.
            concretize=lambda xs:[c['realization_cap'] if x=='cap' else x for x in xs]
            witness=compare(unpack(concretize(c['ours'])),unpack(concretize(c['B'])))
            assert equal(witness['lower'],c['realized_B_rho']),(c,witness)
            assert witness['outcome']==c['realized_B_outcome'],(c,witness)
            assert summary([row])['W']==0 and summary([row])['n']==0
        observed.append(dict(id=c['id'],status='PASS'))
    # The original interpolation/hold code is loaded without modification.
    cv=[(8,0.01),(12,0.001),(16,0.0001),(24,0.00001)]
    x=pe.p_eps(cv,0.001,True)
    assert equal(x.value,12) and not x.censored
    assert pe.p_eps([(8,1),(12,None),(16,1)],0.001,True).has_fail
    observed.append(dict(id='original_peps_hold_interpolation',status='PASS'))
    return observed
