from shortlist import *
import re
def rows_from_scores(s,positive=False):
    return [[(int(i),float(row[i])) for i in ids] for row,ids in zip(s,top(s,100,positive))]

def feedback(e,x,q,bm,idf,tok,bscore,dx,dq,dscore,sp,learned):
    def combine(name,legs,mats):
        pack=assemble(legs,100,mats)
        ids,_=rank(pack[0],normalize(pack,'z',True),[2,1,1])
        e.add('stack/'+name,ids)
    # Relevance model: softmax on BM25 divided by mean positive feedback score,
    # mixture of document language models, truncate, then renormalize.
    for count in (3,10):
        indptr=[0]; cols=[]; weights=[]
        for row in e.b:
            hits=row[:count]
            if hits:
                scores=np.array([s for j,s in hits])
                weights.extend(np.exp((scores-scores.max())/scores.mean()))
                cols.extend(j for j,s in hits)
            indptr.append(len(cols))
        f=sparse.csr_matrix((weights,cols,indptr),shape=bscore.shape)
        model=(f @ x.multiply(1/np.maximum(1,x.sum(axis=1).A))).tocsr()
        for terms in (10,30):
            rm=model.copy()
            for a,b in zip(rm.indptr[:-1],rm.indptr[1:]):
                v=rm.data[a:b]; ids=rm.indices[a:b]
                v[np.lexsort((ids,-v))[terms:]]=0
                v/=max(1e-15,v.sum())
            rm.eliminate_zeros()
            expansion=(rm@bm.T.tocsr()).toarray()*np.maximum(1,q.sum(axis=1).A)
            for w in (.2,.5):
                s=(1-w)*bscore+w*expansion
                rows=rows_from_scores(s,True)
                key=f'rm3/n{count}/t{terms}/w{w}'
                e.add(key,[[j for j,_ in r] for r in rows])
                combine(key,[e.d,rows,learned],[dscore,s,sp])
    exact=top(dscore,100)
    e.add('rocchio/control',[r[:10] for r in exact])
    combine('rocchio/control',[rows_from_scores(dscore),e.b,learned],[dscore,bscore,sp])
    for count in (3,10):
        for w in (.25,.5,1.):
            updated=dq+w*dx[np.array(exact)[:,:count]].mean(axis=1)
            updated/=np.linalg.norm(updated,axis=1,keepdims=True)
            s=1-(1-updated@dx.T).astype(np.float32).astype(float)
            rows=rows_from_scores(s)
            name=f'rocchio/n{count}/beta{w}'
            e.add(name,[[i for i,_ in r] for r in rows])
            combine(name,[rows,e.b,learned],[s,bscore,sp])

def boosts(e,tok,idf):
    n=e.data['n']; text=e.data['texts']
    raw=[re.findall(r'[^\W_]+',t.lower()) for t in text[:n]+text[2*n:]]
    stack,ss,_=read(f'cache/{e.ds}.native.100.top')
    e.add('stack',stack)
    keys=('whole','exact2','stem2','near5','idfnear','cover')
    def features(q,j):
        a,b=raw[q+n],raw[j]
        exact=set(zip(a,a[1:]))
        whole=len(a)>=2 and (' '+' '.join(a)+' ') in (' '+' '.join(b)+' ')
        phrase=len(exact.intersection(zip(b,b[1:])))/max(1,len(exact))
        u,v=tok[q+n],tok[j]
        pairs=set(zip(u,u[1:]))
        pos={}
        for i,t in enumerate(v):
            if t in uq[q]: pos.setdefault(t,[]).append(i)
        hits=near=wt=tot=0
        for l,r in pairs:
            dist=min((j-i for i in pos.get(l,()) for j in pos.get(r,()) if j>i),default=10000)
            hits+=dist==1; near+=dist<=5
            mass=idf[l]+idf[r]; tot+=mass
            if dist<=5: wt+=mass/dist
        return whole,phrase,hits/max(1,len(pairs)),near/max(1,len(pairs)),wt/max(tot,1e-10),len(pos)/max(1,len(uq[q]))
    uq=[set(t) for t in tok[n:]]
    for kind,rows in [('lex',e.b),('stack',[list(zip(js,s)) for js,s in zip(stack,ss)])]:
        vals={k:[] for k in keys}
        for i,row in enumerate(rows):
            v=np.array([features(i,j) for j,s in row],float).reshape(-1,len(keys))
            for k,col in zip(keys,v.T): vals[k].append(col)
        for k in keys:
            for w in (.05,.15,.3,.6):
                out=[]
                for row,v in zip(rows,vals[k]):
                    if not row:
                        out.append([]);continue
                    ids,s=map(np.array,zip(*row))
                    base=s/max(s.max(),1e-12) if kind=='lex' else (s-s.min())/max(1e-12,np.ptp(s))
                    out.append(ids[np.lexsort((ids,-(base+w*v)))[:10]])
                e.add(f'{kind}/boost/{k}/{w}',out)

def run(ds):
    e=Eval(ds)
    a=lexical(ds)
    sp,_=sparse_data(ds,model,dc,qc)
    learned=read(f'cache/{ds}.{model}.sparse.pkl')[dc,qc]['lists']
    feedback(e,*a[:-1],*dense_data(ds),sp,learned)
    boosts(e,a[4],a[3])
    e.flush('feedback')
if __name__=='__main__':
    for ds in sys.argv[1:] or sets: run(ds)
