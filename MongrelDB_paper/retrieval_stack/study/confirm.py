from shortlist import *
def run(ds,scope=False):
    tag='rls' if scope else 'native'
    e=Eval(ds,'scope' if scope else 'base')
    real=read(f'cache/{ds}.{tag}.pkl')
    assert real['ev']==e.base['ev'] and real['own']==e.base['own']
    *_,bm,ub=lexical(ds)
    _,_,dense=dense_data(ds)
    sp,_=sparse_data(ds,model,dc,qc)
    idx=[q for q,a,t in real['ev']]
    mats=[m[idx] for m in (dense,bm,sp)]
    def store(name,rows,**kw):
        assert all(all(j<0 or a is None or real['own'][j]==a for j in row) for row,(_,a,_) in zip(rows,real['ev']))
        e.add(name,rows,**kw)
    for k in ('fair','sparse10'):
        store(k,[[i for i,c in row] for row in real['lists'][k]],engine_ms=pct(real['ms'][k]))
    if not scope: assert np.array_equal(e.val['rrf60'],read(f'cache/{ds}.baseline.scores')[0]['rrf60'])
    for dp in [20,50,100]:
        rows=real['lists'][f'lists{dp}']
        legs=[components(rows,k) for k in 'dsl']
        pack=assemble(legs,dp,mats)
        scores=normalize(pack,'z',True)
        ids,s=rank(pack[0],scores,[2,1,1],50)
        assert (ids[:,:min(20,dp)]>=0).all()
        store(f'stack{dp}',ids,source_ms=pct(real['ms'][f'timing{dp}']),union_mean=float((pack[0]>=0).sum(axis=1).mean()))
        store(f'rrf60native3_{dp}',[[j for j,c in row] for row in rows],engine_ms=pct(real['ms'][f'timing{dp}']))
        for k,v in [('db',[0,1]),('dl',[0,2]),('bl',[1,2])]:
            reduced=assemble([legs[a] for a in v],dp,[mats[a] for a in v])
            store(f'{k}{dp}',rank(reduced[0],normalize(reduced,'z',True),[[2,1,1][a] for a in v],10)[0])
        if not scope:
            assert np.allclose(e.val[f'stack{dp}'],read(f'cache/{ds}.short.scores')[0][f'depth/z/fill/k{dp}/2,1,1'])
        if dp==50:
            for c in (1,3,5,10,20,30,60):
                pair=assemble(legs[:2],dp)
                store(f'rrf{c}check',rank(pair[0],normalize(pair,'rr'+str(c)),[1,1],10)[0])
            for c in (1,60):
                assert np.array_equal(e.val[f'rrf{c}check'],e.val['fair' if c==1 else 'rrf60'])
        save(f'cache/{ds}.{tag}.{dp}.top',(ids,s,real['ev']))
    for k in ('fair','rrf60','stack20','stack50','stack100','db100','dl100','bl100'):
        print(ds,tag,k,round(e.val[k].mean(),6),e.extra.get(k,''),flush=True)
    e.flush(tag)
if __name__=='__main__':
    for ds in sets: run(ds)
    run(sets[0],True)
