from evaluate import *
methods=('mm','tm','bound','z')
pair_weights=((1,.5),(1,1),(1,1.5))
triple_weights=((1,1,1),(2,1,1),(2,1,2),(1,1,2),(2,1,3),(1,2,2),(1,2,1),(1,1,3))
shortlist=[(m,dc,qc) for m in models for dc,qc in ((0,0),(128,32))]
def fuse(e,name,lists,matrices,bounds,weights,depths):
    for dp in depths:
        for complete in (False,True):
            pack=assemble(lists,dp,matrices if complete else None)
            for method in (methods if complete else methods+('rr1','rr5','rr10','rr60')):
                norm=normalize(pack,method,complete,bounds)
                for w in weights:
                    ids,_=rank(pack[0],norm,w,10)
                    key=f'{name}/{method}/{"fill" if complete else "cut"}/k{dp}/'+','.join(map(str,w))
                    e.add(key,ids)
def run(ds):
    e=Eval(ds)
    _,_,dense=dense_data(ds)
    *_,bm,ub=lexical(ds)
    bounds=[np.ones(len(e.rel)),ub]
    fuse(e,'pair',[e.d,e.b],[dense,bm],bounds,pair_weights,[20,50,100])
    for m,dc,qc in shortlist:
        sp,sb=sparse_data(ds,m,dc,qc)
        rows=read(f'cache/{ds}.{m}.sparse.pkl')[dc,qc]['lists']
        key=f'{m}/d{dc}q{qc}'
        fuse(e,key,[e.d,e.b,rows],[dense,bm,sp],bounds+[sb],triple_weights,[50])
        fuse(e,'dl/'+key,[e.d,rows],[dense,sp],[bounds[0],sb],pair_weights,[50])
        print(ds,key,flush=True)
    e.flush('fusion')
if __name__=='__main__':
    for ds in sys.argv[1:] or sets: run(ds)
