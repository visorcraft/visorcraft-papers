from evaluate import *
from latency import timed
ces=('ce_minilm6','ce_minilm12','ce_bge_base')
depths=(10,20,30,50)
dp=100
def generate(ds,model,tag='native',depths=depths):
    path=f'cache/{ds}.{tag}.{dp}.{model}.logits'
    d=data(ds)
    ids,_,ev=read(f'cache/{ds}.{tag}.{dp}.top')
    c=MC()
    def call(i,k):
        q,a,_=ev[i]
        docs=[d['texts'][j] for j in ids[i,:k] if j>=0]
        x,t=timed(c,op='rerank',model=model,query=d['texts'][2*d['n']+q],docs=docs)
        assert np.isfinite(x['scores']).all() and len(x['scores'])==len(docs)
        return x['scores'],t,x['ms']
    out=read(path) if Path(path).exists() else {}
    for k in sorted(depths,reverse=True):
        if k in out: continue
        order=np.random.default_rng(77).permutation(len(ev))
        for i in order[:5]: call(i,k)
        count=len(ev) if k==max(depths) else 64
        scores=np.full((len(ev),k),np.nan)
        latency=[]
        for j,i in enumerate(order[:count]):
            s,t,ms=call(i,k)
            scores[i,:len(s)]=s
            latency.append([t,ms])
            if j%200==0: print(ds,tag,model,k,j,round(t,1),time.ctime(),flush=True)
        out[k]=scores,np.array(latency)
        save(path,out)
        print(ds,tag,model,k,pct(np.array(latency)[:,0]),flush=True)

def score(ds,tag='native',models=ces,depths=depths):
    ids,fused,ev=read(f'cache/{ds}.{tag}.{dp}.top')
    e=Eval(ds,'base' if tag=='native' else 'scope')
    e.add('stack',ids)
    for model in models:
        record=read(f'cache/{ds}.{tag}.{dp}.{model}.logits')
        for k in depths:
            a,ms=record[k]
            full=record[max(depths)][0][:,:k]
            use=a if np.isfinite(a[ids[:,:k]>=0]).all() else full
            valid=ids[:,:k]>=0
            assert np.isfinite(use[valid]).all()
            def norm(x):
                lo=np.where(valid,x,np.inf).min(axis=1,keepdims=True)
                hi=np.where(valid,x,-np.inf).max(axis=1,keepdims=True)
                return np.where(valid,(x-lo)/(hi-lo).clip(min=1e-12),0.)
            for w in [.25,.5,.75,1.]:
                combined=(1-w)*norm(fused[:,:k])+w*norm(use)
                ranked=np.take_along_axis(ids[:,:k],np.argsort(-np.where(valid,combined,-np.inf),kind='stable'),axis=1)
                key=f'ce/{model}/k{k}/w{w}'
                e.add(key,ranked,rpc_ms=pct(ms[:,0]),server_ms=pct(ms[:,1]),score_batch_depth=k if use is a else max(depths),
                      mean_abs_logit_drift=float(np.nanmean(abs(a-full))))
    e.flush('ce' if tag=='native' else 'ce_scope')
if __name__=='__main__':
    for m in ces:
        for ds in sets: generate(ds,m)
        for ds in sets: score(ds,models=ces[:ces.index(m)+1])
