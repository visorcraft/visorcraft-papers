from shortlist import *
def measure(ds,scope=False,warm=False):
    tag='timing_rls' if scope else 'timing'
    if warm: tag+='warm'
    reqs=[(f'lex{k}','lex',10,k,60) for k in (10,20,50,100)]
    reqs.extend([(f'stack{k}','stack',10,k,60) for k in (20,50,100)])
    if warm: reqs=[(key,"warm_"+leg,k,ck,c) for key,leg,k,ck,c in reqs]
    collect(ds,tag,reqs,scope,sparse=str(HERE/f'cache/{ds}.chosen.sparse'),triple=True,stats=True)
    real=read(f'cache/{ds}.{tag}.pkl')
    e=Eval(ds,'scope' if scope else 'base')
    ref=read(f'cache/{ds}.{"rls" if scope else "native"}.scores')[0]
    for key,r in real['lists'].items():
        ids=[[j for j,c in row] for row in r]
        e.add(key,ids,adapter_ms=pct(real['ms'][key]))
        if key.startswith('stack'):
            topids=read(f'cache/{ds}.{"rls" if scope else "native"}.{key[5:]}.top')[0]
            assert np.array_equal(ids,topids[:,:10])
            assert np.array_equal(e.val[key],ref[key])
        if not scope and key=='lex100':
            assert np.array_equal(e.val[key],read(f'cache/{ds}.feedback.scores')[0]['lex/boost/stem2/0.3'])
    e.flush(tag)
if __name__=='__main__':
    warm='warm' in sys.argv
    for ds in sets: measure(ds,False,warm)
    measure(sets[0],True,warm)
