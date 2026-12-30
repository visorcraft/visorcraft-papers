"""Combine per-query nDCG, paired bootstrap and leave-one-dataset-out checks."""
from common import *
from evaluate import pct
import re
NBOOT=5000
seed=37934
def scores(ds,scoped=False,partial=False):
    values={}; meta={}
    parts=['rls','timing_rlswarm','timing_rls','ce_scope'] if scoped else ['baseline','fusion','short','feedback','cost','native','timingwarm','timing','ce']
    if not partial: parts.append('online_scope' if scoped else 'online')
    for part in parts:
        path=Path(f'cache/{ds}.{part}.scores')
        if not path.exists() and partial: continue
        v,m=read(path)
        for k,r in v.items():
            if k in values: assert np.array_equal(values[k],r),(k,part)
            values[k]=r
        for k,row in m.items():
            if k not in meta: meta[k]={}
            for key,a in row.items():
                if key=='adapter_ms':
                    key='rust_hot_ms' if part.endswith('warm') else 'rust_projection_ms'
                meta[k][key]=a
    assert np.array_equal(values['stack'],values['stack100']) if 'stack' in values else partial
    if scoped:
        for name,tag in [('fair','rls'),('stack100','timing_rlswarm'),('lex50','timing_rlswarm'),('rrf60','scope')]:
            meta[name]['individual_ms']=read(f'cache/{ds}.{tag}.pkl')['ms'][name]
    return values,meta

def compare(k):
    if k=='online_stack':return 'stack100'
    if k=='online_rerank':return 'online_stack'
    if k.startswith(('lex','rm3/')):return 'bm'
    if k=='rocchio/control':return 'd10'
    if k=='stack/rocchio/control':return 'stack100'
    if k.startswith('rocchio/'):return 'rocchio/control'
    if k.startswith(('dense','ann/','construction/')):return 'd10'
    if k.startswith('stack/rocchio/'):return 'stack/rocchio/control'
    if k.startswith('stack_ann/'):return 'stack'+k.rsplit('k',1)[1]
    if re.fullmatch(r'(db|dl|bl)\d+',k):return 'stack'+k[2:]
    if k.startswith(('stack/','ce/')):return 'stack100'
    if k.startswith(('sparse/','sparse10')):return 'bm'
    if k.startswith(('cost/','triple/','os_','granite_','depth/','stack','pair/')):return 'fair'
    return 'rrf60'

def ci(samples):
    return np.percentile(samples,[2.5,97.5],axis=0).T.tolist()
def bootstrap(n,random_seed):
    rng=np.random.default_rng(random_seed)
    return rng.multinomial(n,np.full(n,1/n),size=NBOOT)/n

def tabulate(trials,names,keys=None):
    ks=sorted(keys or trials[0][0])
    index={k:i for i,k in enumerate(ks)}
    refs=[compare(k) for k in ks]
    if 'd10' not in index: refs=['rrf60' if k=='d10' else k for k in refs]
    comp=[index[r] for r in refs]
    records={k:dict(reference=r) for k,r in zip(ks,refs)}
    avg=None; samp=None
    def add(ds,mean,sim,meta):
        delta=mean-mean[index['rrf60']]
        intervals=ci(sim-sim[:,index['rrf60'],None])
        dif=mean-mean[comp]; inc=ci(sim-sim[:,comp])
        for i,k in enumerate(ks):
            records[k][ds]=dict(ndcg10=mean[i],gain=delta[i],ci95=intervals[i],increment=dif[i],increment_ci95=inc[i],**meta.get(k,{}))
    for i,((v,m),ds) in enumerate(zip(trials,names)):
        matrix=np.stack([v[k] for k in ks],axis=1)
        assert np.isfinite(matrix).all()
        weights=bootstrap(len(matrix),seed+i)
        mean=matrix.mean(axis=0)
        sim=weights@matrix
        add(ds,mean,sim,m)
        if avg is None: avg=mean.copy();samp=sim.copy()
        else: avg+=mean;samp+=sim
    if len(names)>1: add('macro',avg/len(names),samp/len(names),{})
    return records

def paired(trials,choice,ref):
    out={}; macro=[];means=[]
    for i,(v,_) in enumerate(trials):
        a=v[choice]-v[ref]
        means.append(float(a.mean()))
        macro.append(bootstrap(len(a),seed+i)@a)
        out[sets[i]]=dict(gain=means[-1],ci95=ci(macro[-1]))
    out['macro']=dict(gain=np.mean(means),ci95=ci(np.mean(macro,axis=0)))
    return out

def lodo(records):
    # All grid points within a family compete using only the other two sets.
    families={'rrf':(r'rrf/\d+/b1/k50$','rrf60'),
              'lexical':(r'lex/boost/','bm'),
              'fusion':(r'(cost/|(?:os_|granite_)|depth/|pair/|dl/)','rrf60'),
              'bounded_sparse':(r'cost/.*/d128q32/','rrf60'),
              'depth':(r'depth/z/fill/k\d+/2,1,1$','rrf60'),
              'rerank':(r'ce/','stack100'),
              'dense_build':(r'construction/(16.100|16.300|32.100|diverse|recip|both)/100$','d10')}
    out={}
    for family,(pattern,ref) in families.items():
        keys=sorted(k for k in records if re.match(pattern,k))
        if not keys: continue
        out[family]={}
        for held in sets:
            def score(k):return np.mean([records[k][ds]['ndcg10'] for ds in sets if ds!=held])
            best=max(keys,key=score)
            gain=records[best][held]['ndcg10']-records[ref][held]['ndcg10']
            out[family][held]=dict(selected=best,train_macro=score(best),ndcg10=records[best][held]['ndcg10'],gain=gain,reference=ref)
    return out

def tidy(obj):
    if isinstance(obj,dict):return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj,list):return [tidy(v) for v in obj]
    if isinstance(obj,(float,np.floating)):return round(float(obj),10)
    if isinstance(obj,np.integer):return int(obj)
    return obj

def main(partial):
    trials=[scores(ds,partial=partial) for ds in sets]
    records=tabulate(trials,sets)
    folds=lodo(records)
    print(len(records),json.dumps(tidy(folds),indent=1),flush=True)
    pairs=[
        ('stack100','rrf60'),('stack100','fair'),('stack100','stack50'),('stack100','db100'),('stack100','dl100'),('stack100','bl100'),
        ('stack100','cost/granite_sparse/d0q0/z/fill/k100/2,1,1'),
        ('stack100','cost/granite_sparse/d128q32/z/cut/k100/2,1,1'),
        ('stack100','cost/granite_sparse/d128q32/mm/fill/k100/2,1,1'),
        ('stack100','cost/granite_sparse/d128q32/z/fill/k100/1,1,1'),
        ('stack100','cost/os_v2/d128q32/z/fill/k100/2,1,1'),
        ('stack100','cost/os_doc_v2/d128q32/z/fill/k100/2,1,1'),
        ('lex50','bm'),('lex50','lex10'),('fair','rrf60'),('construction/recip/100','d10')]
    if not partial:
        pairs.extend([('online_rerank','ce/ce_bge_base/k20/w0.25'),('online_stack','stack100')])
    comparisons={k+' minus '+r:paired(trials,k,r) for k,r in pairs}
    sv,sm=scores(sets[0],True,partial)
    ev=read('cache/fiqadev.scope.pkl')['ev']
    scope={}
    for tier in ['all',*TIERS]:
        mask=np.array([tier=='all' or t==tier for _,_,t in ev])
        mm={}
        for key,info in sm.items():
            mm[key]={k:v for k,v in info.items() if k!='individual_ms'} if tier=='all' else {}
            if 'individual_ms' in info:
                mm[key]['measured_ms']=pct(np.array(info['individual_ms'])[mask])
        scope[tier]=dict(n=int(mask.sum()),variants=tabulate([({k:r[mask] for k,r in sv.items()},mm)],['fiqadev']))
    out=dict(sparse_preparation={m:{ds:read(f'cache/{ds}.{m}.sparse.time') for ds in sets} for m in models},
             single_granite_query_check={ds:read(f'cache/{ds}.single') for ds in sets},
             commit='3793d4c36c901e902b6fe033b15aa5df35478f5a',
             config_sha256='a4f97068b4319b7a454213669fae31891aac0aafdb802e19916cf9f288e2a417',
             configurations=dict(same_pipeline_rrf='fair',stack='stack100',stack_rerank='ce/ce_bge_base/k20/w0.25',lexical_only='lex50'),
             metric='hybrid.py metrics()[0], nDCG@10',baseline='rrf60',gain='variant minus rrf60',increment='variant minus reference',
             ci='paired percentile bootstrap by query, fixed sample sizes within each split, equal dataset weights for macro',
             bootstrap_replicates=NBOOT,seed=seed,counts={ds:len(data(ds)['qrels']) for ds in sets},variants=records,
             paired_comparisons=comparisons,leave_one_dataset_out=folds,scoped_seed0=scope)
    path=Path('cache/preview.json' if partial else 'ablation.json')
    path.write_text(json.dumps(tidy(out),indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main('preview' in sys.argv)
