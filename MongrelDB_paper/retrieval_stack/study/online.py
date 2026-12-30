"""Sequential warm replay with the frozen model pair, using authorized sidecar ids."""
from shortlist import *
from collect import Study
import hashlib, tempfile, threading
config=Path('frozen_config.json').read_bytes()
assert hashlib.sha256(config).hexdigest()=='a4f97068b4319b7a454213669fae31891aac0aafdb802e19916cf9f288e2a417'
cfg=json.loads(config)
rr=cfg['stack_rerank']['rerank']
sparse_cfg=cfg['stack']['retrievers']['sparse']
manifest=json.loads((ROOT/'models/manifest.json').read_text())
for s in [rr,sparse_cfg]:
    assert all(manifest[s['model']][k]==s[k] for k in ['id','revision'])
def run(ds,scope=False):
    tag='online_scope' if scope else 'online'
    path=f'cache/{ds}.{tag}.pkl'
    e=Eval(ds,'scope' if scope else 'base')
    ev=e.base['ev'];own=e.base['own'];d=e.data;n=d['n']
    if not Path(path).exists():
        c=MC()
        rows=[];lat=[]
        with tempfile.TemporaryDirectory(dir=HERE/'cache') as tmp:
            class Live(Study):
                def __init__(self):
                    self.dir=tmp; self.D=d; self.tl=threading.local(); self.conns=[]
                    self.users=sorted({a for _,a,_ in ev if a})
                    self.cfg=dict(sparse=str(HERE/f'cache/{ds}.chosen.sparse'),triple=True,stats=True)
                    self.start(False)
            s=Live()
            try:
                s.load([(i,0,i,own[i]) for i in range(n)])
                for i,(q,a,tier) in enumerate(ev[:10]+ev):
                    query=d['texts'][2*n+q]
                    t=time.perf_counter()
                    reply=c(op='sparse',model=sparse_cfg['model'],mode='query',texts=[query])
                    terms=sorted(sorted(reply['vecs'][0],key=lambda z:(-z[1],z[0]))[:sparse_cfg['max_terms_query']])
                    r=s.rpc(op='search',leg='warm_stack',acl=a,vec=2*n+q,terms=terms,k=rr['candidate_limit'],ck=100)
                    elapsed=(time.perf_counter()-t)*1000
                    hits=r['hits']
                    assert len(hits)==20 and all(h[2]==own[h[0]] and (not a or h[2]==a) for h in hits)
                    ids=[h[0] for h in hits]
                    fused=np.array([h[5] for h in hits])
                    cross=c(op='rerank',model=rr['model'],query=query,docs=[d['texts'][j] for j in ids])
                    logits=np.array(cross['scores'])
                    assert np.isfinite(logits).all() and len(logits)==len(ids)
                    def unit(x):return (x-x.min())/max(rr['range_floor'],np.ptp(x))
                    score=rr['fused_weight']*unit(fused)+rr['raw_logit_weight']*unit(logits)
                    ranked=np.array(ids)[np.argsort(-score,kind='stable')]
                    total=(time.perf_counter()-t)*1000
                    rows.append((ids,ranked))
                    lat.append([elapsed,total,r['us']/1000,reply['ms'],cross['ms']])
                    if i%200==0: print(ds,tag,i,time.ctime(),flush=True)
            finally:
                s.close()
        save(path,(rows[10:],np.array(lat[10:])))
    rows,lat=read(path)
    e.add('online_stack',[row[0] for row in rows],wall_ms=pct(lat[:,0]),rust_hot_ms=pct(lat[:,2]),sparse_server_ms=pct(lat[:,3]))
    e.add('online_rerank',[row[1] for row in rows],wall_ms=pct(lat[:,1]),rerank_server_ms=pct(lat[:,4]))
    for k in ['online_stack','online_rerank']: print(ds,tag,k,e.val[k].mean(),e.extra[k],flush=True)
    e.flush(tag)
for ds in sets: run(ds)
run(sets[0],True)
