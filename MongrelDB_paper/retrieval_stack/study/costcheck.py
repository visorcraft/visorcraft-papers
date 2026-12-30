from shortlist import *
def run(ds):
    e=Eval(ds)
    _,_,dense=dense_data(ds)
    *_,bm,ub=lexical(ds)
    for m in models:
        records=read(f'cache/{ds}.{m}.sparse.pkl')
        for d,q in [(0,0),(128,0),(0,32),(128,32),(64,16)]:
            sp,sb=sparse_data(ds,m,d,q)
            r=records[d,q]
            fuse(e,f'cost/{m}/d{d}q{q}',[e.d,e.b,r['lists']],[dense,bm,sp],
                 [np.ones(len(e.rel)),ub,sb],[(2,1,1),(1,1,1),(2,1,2)],[100])
        print(ds,m,flush=True)
    e.flush('cost')
if __name__=='__main__':
    for ds in sys.argv[1:] or sets: run(ds)
