from common import *
def timed(c,**kw):
    t=time.perf_counter()
    a=c(**kw)
    return a,(time.perf_counter()-t)*1000
if __name__=='__main__':
    c=MC()
    for m in models:
        for ds in sets:
            if Path(f'cache/{ds}.{m}.queryms').exists(): continue
            d=data(ds)
            qs=d['texts'][2*d['n']:]
            obs=[]
            for i in np.random.default_rng(71).permutation(len(qs))[:105]:
                a,ms=timed(c,op='sparse',model=m,mode='query',texts=[qs[i]])
                obs.append([ms,a['ms']])
            print(m,ds,np.percentile(obs[5:],[50,95],axis=0),flush=True)
            save(f'cache/{ds}.{m}.queryms',np.array(obs[5:]))
