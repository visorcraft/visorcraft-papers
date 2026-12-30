"""Validate the lock, saved results, real candidate lists, bootstrap and scope."""
from report import *
import hashlib
cfg=Path('frozen_config.json').read_bytes()
a=json.loads(Path('ablation.json').read_bytes())
assert hashlib.sha256(cfg).hexdigest()==a['config_sha256']=='a4f97068b4319b7a454213669fae31891aac0aafdb802e19916cf9f288e2a417'
assert set(json.loads(cfg))==set(a['configurations'])
assert a['counts']==dict(zip(sets,[500,809,324]))
def validate_grid(grid,ds_names):
    for k,row in grid.items():
        ref=row['reference']
        for ds in ds_names:
            r=row[ds]
            assert 0<=r['ndcg10']<=1
            for key,base,ci_name in [('gain','rrf60','ci95'),('increment',ref,'increment_ci95')]:
                assert abs(r[key]-(r['ndcg10']-grid[base][ds]['ndcg10']))<2e-9,(k,ds)
                lo,hi=r[ci_name]
                assert -1<=lo<=hi<=1
validate_grid(a['variants'],[*sets,'macro'])
for tier,obj in a['scoped_seed0'].items():
    validate_grid(obj['variants'],['fiqadev'])
    for key in a['configurations'].values():
        r=obj['variants'][key]['fiqadev']
        assert r['increment' if key=='lex50' else 'gain']>=0
for index,ds in enumerate(sets):
    v,m=scores(ds)
    assert v.keys()==a['variants'].keys()
    for key,vals in v.items():
        assert abs(vals.mean()-a['variants'][key][ds]['ndcg10'])<1e-9
    weights=bootstrap(len(v['rrf60']),seed+index)
    for k in a['configurations'].values():
        assert a['variants'][k][ds]['increment']>0
        assert np.allclose(ci(weights@(v[k]-v['rrf60'])),a['variants'][k][ds]['ci95'],atol=1e-9)
    assert np.array_equal(v['fair'],v['rrf/1/b1/k50'])
    assert np.array_equal(v['stack100'],v['cost/granite_sparse/d128q32/z/fill/k100/2,1,1'])
    assert np.array_equal(v['db100'],v['pair/z/fill/k100/1,0.5'])
    assert np.array_equal(v['bm10'],v['bm']) and np.array_equal(v['dense'],v['d10'])
    for scope in ([False,True] if index==0 else [False]):
        tag='rls' if scope else 'native'
        ids,_,ev=read(f'cache/{ds}.{tag}.100.top')
        actual=read(f'cache/{ds}.{tag}.pkl')
        assert len(ev)==len(set(q for q,_,_ in ev))
        assert all(a is None or all(actual['own'][j]==a for j in row if j>=0) for row,(_,a,_) in zip(ids,ev))
        for suffix in ('','warm'):
            timing=read(f'cache/{ds}.timing'+('_rls' if scope else '')+suffix+'.pkl')
            rows=timing['lists']['stack100']
            assert np.array_equal([[h[0] for h in r] for r in rows],ids[:,:10])
assert sum(r['n'] for name,r in a['scoped_seed0'].items() if name!='all')==420
assert all(a['variants'][name]['macro']['increment_ci95'][0]>0 for name in a['configurations'].values())
assert all(a['leave_one_dataset_out'][k][ds]['gain']>0 for ds in sets for k in ['rrf','fusion','bounded_sparse','depth','rerank'])
print('Validated',len(a['variants']),'variants, all frozen profiles, scope ownership and paired intervals.')
