from common import *
from scipy import sparse
import struct

def pct(x):
    p=np.percentile(x,[50,95])
    return dict(p50=float(p[0]),p95=float(p[1]),n=len(x))

def scale(x):
    lo=x.min(axis=1,keepdims=True)
    return (x-lo)/np.maximum(1e-15,x.max(axis=1,keepdims=True)-lo)

def components(rows,key):
    result=[]
    for row in rows:
        parts=sorted((rank,i,s) for i,cs in row for name,rank,s in cs if name==key)
        assert [t[0] for t in parts]==list(range(1,len(parts)+1))
        result.append([(i,s) for _,i,s in parts])
    return result

def top(scores,depth,positive=False):
    result=[]
    for row in scores:
        ids=np.flatnonzero(row>0) if positive else np.arange(row.size)
        if len(ids)>depth:
            threshold=np.partition(row[ids],-depth)[-depth]
            ids=ids[row[ids]>=threshold]
        result.append(ids[np.argsort(-row[ids],kind='stable')[:depth]])
    return result

def sparse_data(ds,m,dc=0,qc=0,write=False):
    n=data(ds)['n']
    raw=Path(f'cache/{ds}.{m}.sparse').read_bytes()
    dims=[]; weights=[]; offsets=[0]; output=[]; pos=0
    while pos<len(raw):
        count,=struct.unpack_from('<I',raw,pos)
        pos+=4
        row=np.frombuffer(raw,dtype=[('i','<u4'),('w','<f4')],offset=pos,count=count)
        pos+=count*8
        idx=len(offsets)-1
        if n<=idx<2*n:
            offsets.append(offsets[-1])
            continue
        cap=dc if idx<n else qc
        if cap and len(row)>cap:
            row=row[np.sort(np.argsort(-row['w'],kind='stable')[:cap])]
        if write: output.append(struct.pack('<I',len(row))+row.tobytes())
        dims.append(row['i']); weights.append(row['w']); offsets.append(offsets[-1]+len(row))
    if write:
        Path(f'cache/{ds}.chosen.sparse').write_bytes(b''.join(output[:n]+output))
    a=sparse.csr_matrix((np.concatenate(weights).astype(float),np.concatenate(dims),offsets))
    x,y=a[:n],a[2*n:]
    return (y@x.T.tocsr()).toarray(),np.asarray(y@x.max(axis=0).toarray().ravel())

def lexical(ds):
    d=data(ds); n=d['n']
    tok=json.loads(Path(f'cache/{ds}.tokens').read_bytes())
    vocab={}
    ids=[[vocab.setdefault(t,len(vocab)) for t in row] for row in tok[:n]+tok[2*n:]]
    flat=np.fromiter((t for row in ids for t in row),dtype=np.int32)
    lengths=np.array([len(r) for r in ids])
    tf=sparse.csr_matrix((np.ones(len(flat)),flat,np.r_[0,lengths.cumsum()]),shape=(len(ids),len(vocab)))
    tf.sum_duplicates()
    x=tf[:n]; q=tf[n:]; q.data[:]=1
    dl=lengths[:n]
    df=x.getnnz(axis=0)
    idf=np.log((np.count_nonzero(dl)+1)/(df+.5))*(df>0)
    k,b=float(np.float32(1.2)),.75
    bm=x.copy()
    denom=k*(1-b+b*dl/dl[dl>0].mean())
    bm.data*= (1+k)*idf[bm.indices]/(bm.data+np.repeat(denom,np.diff(bm.indptr)))
    return x,q,bm,idf,ids,(q@bm.T.tocsr()).toarray(),(1+k)*(q@idf)

def dense_data(ds):
    d=data(ds);n=d['n']
    v=d['V'].astype(float)
    v/=np.linalg.norm(v,axis=1)[:,None]
    x,y=v[:n],v[2*n:]
    return x,y,1-(1-y@x.T).astype(np.float32).astype(float)

class Eval:
    def __init__(self,ds,tag='base'):
        self.ds=ds
        self.data=data(ds)
        self.base=read(f'cache/{ds}.{tag}.pkl')
        self.rel=[self.data['qrels'][q] for q,_,_ in self.base['ev']]
        self.val={}; self.extra={}
        for name,rows in self.base['lists'].items():
            self.add(name,[[i for i,c in row] for row in rows],engine_ms=pct(self.base['ms'][name]))
        self.d=components(self.base['lists']['dense'],'d')
        self.b=components(self.base['lists']['bm'],'s')
    def add(self,name,ids,**extra):
        assert name not in self.val and len(ids)==len(self.rel),name
        self.val[name]=np.array([metrics(l,r)[0] for l,r in zip(ids,self.rel)])
        if extra: self.extra[name]=extra
    def flush(self,part):
        save(f'cache/{self.ds}.{part}.scores',(self.val,self.extra))

def assemble(lists,depth,matrices=None):
    # Pad unions with a sentinel. Ascending ids make stable score ties deterministic.
    shape=(len(lists[0]),len(lists)*depth)
    ids=np.full(shape,-1,dtype=np.int32)
    ranks=np.zeros((len(lists),*shape),dtype=np.int32)
    vals=np.zeros_like(ranks,dtype=float)
    for i,rows in enumerate(zip(*lists)):
        union=sorted({j for row in rows for j,_ in row[:depth]})
        ids[i,:len(union)]=union
        pos={j:k for k,j in enumerate(union)}
        for a,row in enumerate(rows):
            for rank,(j,s) in enumerate(row[:depth],1):
                ranks[a,i,pos[j]]=rank
                vals[a,i,pos[j]]=s
    if matrices is not None:
        for x,r,m in zip(vals,ranks,matrices):
            filled=m[np.arange(len(ids))[:,None],ids]
            assert np.max(abs(x[r>0]-filled[r>0]),initial=0)<1e-5
            x[r==0]=filled[r==0]
    return ids,ranks,vals

def normalize(pack,method,complete=False,bounds=None):
    ids,ranks,v=pack
    mask=(ids[None,:,:]>=0) if complete else ranks>0
    if method.startswith('rr'):
        assert not complete
        return np.where(mask,1/(float(method[2:])+np.maximum(1,ranks)),0.)
    low=np.where(mask,v,np.inf).min(axis=2,keepdims=True)
    low=np.where(np.isfinite(low),low,0)
    high=np.where(mask,v,0).max(axis=2,keepdims=True)
    if method=='z':
        count=mask.sum(axis=2,keepdims=True).clip(min=1)
        mean=np.where(mask,v,0).sum(axis=2,keepdims=True)/count
        std=np.sqrt(np.where(mask,(v-mean)**2,0).sum(axis=2,keepdims=True)/count)
        return (np.where(mask,v,low)-mean)/np.where(std>1e-12,std,1.)
    if method in ('tm','bound'):
        low=np.zeros_like(low); low[0]=-1
        if method=='bound': high=np.asarray(bounds)[:,:,None]
    return np.where(mask,(v-low)/np.maximum(1e-12,high-low),0.)

def rank(ids,v,weights,limit=50):
    score=sum(w*x for w,x in zip(weights,v))
    score[ids<0]=-np.inf
    j=np.argsort(-score,axis=1,kind='stable')[:,:limit]
    return np.take_along_axis(ids,j,axis=1),np.take_along_axis(score,j,axis=1)

def dense_eval(e,dense):
    ds=e.ds;n=e.data['n']
    graph=read(f'cache/{ds}.16.100.graph')
    exact=np.array(graph[str(n)]['ids'])
    calc=top(dense,50)
    assert np.array_equal(calc,exact)
    assert np.array_equal(np.array([[i for i,s in row[:50]] for row in e.d]),graph['100']['ids'])
    error=max(abs(dense[q,j]-s) for q,row in enumerate(e.d) for j,s in row)
    assert error<1e-6
    for m,c in [(16,100),(16,300),(32,100)]:
        g=read(f'cache/{ds}.{m}.{c}.graph')
        for ef,r in g.items():
            if not ef.isdigit(): continue
            kname={str(n):'exact',str(n-1):'Nminus1'}.get(ef,ef)
            stats={}
            for k in [10,50]:
                lost=[set(t[:k])-set(h[:k]) for h,t in zip(r['ids'],exact)]
                stats[f'recall{k}']=1-sum(map(len,lost))/(k*len(lost))
                stats[f'unreachable_misses{k}']=sum(len(s.intersection(g['unreachable'])) for s in lost)
                stats[f'tie_misses{k}']=sum(sum(dense[q,j]==dense[q,r['ids'][q][k-1]] for j in s) for q,s in enumerate(lost))
            e.add(f'ann/m{m}_efc{c}_ef{kname}',r['ids'],**stats,reachable=g['reachable'],nodes=n,build_s=g['build_s'],graph_ms=pct(r['ms']),baseline_max_score_error=error)

def baseline(ds):
    e=Eval(ds)
    _,_,dense=dense_data(ds)
    dense_eval(e,dense)
    for dp in (10,20,30,50,100):
        pack=assemble([e.d,e.b],dp)
        for c in (1,3,5,10,20,30,60,100):
            norm=normalize(pack,'rr'+str(c))
            for w in (.5,.75,1,1.25,1.5):
                ids,_=rank(pack[0],norm,[1,w],10)
                e.add(f'rrf/{c}/b{w}/k{dp}',ids)
                if (dp,c,w)==(50,60,1):
                    assert np.array_equal(ids,[[i for i,_ in row] for row in e.base['lists']['rrf60']])
    for m in models:
        enc=read(f'cache/{ds}.{m}.queryms')
        results=read(f'cache/{ds}.{m}.sparse.pkl')
        for (dc,qc),r in results.items():
            key=f'{m}/d{dc}q{qc}'
            costs=dict(index_ms=pct(r['ms']),avg_doc_terms=r['dterms']/e.data['n'],avg_query_terms=r['qterms']/len(e.rel),
                       mean_postings=np.mean(r['postings']),packed_posting_bytes=12*r['dterms'],
                       query_rpc_ms_unpruned=pct(enc[:,0]),query_server_ms_unpruned=pct(enc[:,1]))
            e.add('sparse/'+key,[[i for i,s in row] for row in r['lists']],**costs)
            pack=assemble([e.d,e.b,r['lists']],50)
            for method in ('mm','rr10'):
                e.add(f'triple/{key}/{method}',rank(pack[0],normalize(pack,method),[1,1,1],10)[0])
        del results
    e.flush('baseline')
    print(ds,'ok',flush=True)

if __name__=='__main__':
    for ds in sets: baseline(ds)
