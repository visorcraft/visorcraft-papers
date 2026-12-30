from evaluate import *
from collect import collect
from fusion import fuse, triple_weights
model='granite_sparse'
dc,qc=128,32
def run(ds):
    e=Eval(ds)
    _,_,dense=dense_data(ds)
    *_,bm,ub=lexical(ds)
    sp,sb=sparse_data(ds,model,dc,qc,write=True)
    learned=read(f'cache/{ds}.{model}.sparse.pkl')[dc,qc]['lists']
    mats=[dense,bm,sp]
    bounds=[np.ones(len(e.rel)),ub,sb]
    fuse(e,'depth',[e.d,e.b,learned],mats,bounds,[(2,1,1),(2,1,2),(1,1,1)],[10,20,30,50,100])
    g=read(f'cache/{ds}.16.100.graph')
    exact=g[str(data(ds)['n'])]['ids']
    for graph in ['16.100','16.300','32.100','diverse','recip','both']:
        g=read(f'cache/{ds}.{graph}.graph')
        for ef in (['100','150','200','300','500',str(data(ds)['n'])] if graph=='16.100' else ['100','200']):
            r=g[ef]
            tag=graph+'/'+('exact' if int(ef)==data(ds)['n'] else ef)
            e.add('construction/'+tag,r['ids'],reachable=g['reachable'],build_s=g['build_s'],graph_ms=pct(r['ms']),
                  **{f'recall{k}':np.mean([len(set(t[:k]) & set(h[:k]))/k for t,h in zip(exact,r['ids'])]) for k in [10,50]})
            lists=[[(j,dense[i,j]) for j in row] for i,row in enumerate(r['ids'])]
            for dp in (20,50):
                pack=assemble([lists,e.b,learned],dp,mats)
                ids,_=rank(pack[0],normalize(pack,'z',True),[2,1,1],10)
                e.add(f'stack_ann/{tag}/k{dp}',ids)
    e.flush('short')
if __name__=='__main__':
    for ds in sys.argv[1:] or sets: run(ds)
