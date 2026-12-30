"""Check that online, single text sparse inference reproduces the prepared query vectors."""
from shortlist import *
from latency import timed
import struct
c=MC()
for ds in sets:
    if Path(f'cache/{ds}.single').exists(): continue
    d=data(ds)
    raw=Path(f'cache/{ds}.chosen.sparse').read_bytes()
    pos=0
    for i in range(2*d['n']):
        pos+=4+8*struct.unpack_from('<I',raw,pos)[0]
    obs=[]; mismatch=0; changed_ids=0
    text=d['texts'][2*d['n']:]
    for q in text[:5]: c(op='sparse',mode='query',model=model,texts=[q])
    for q in text:
        r,ms=timed(c,op='sparse',mode='query',model=model,texts=[q])
        obs.append([ms,r['ms']])
        v=sorted(sorted(r['vecs'][0],key=lambda t:(-t[1],t[0]))[:qc])
        count=struct.unpack_from('<I',raw,pos)[0]
        expected=list(struct.iter_unpack('<If',raw[pos+4:pos+4+count*8]))
        pos+=4+8*count
        if list(map(tuple,v))!=expected: mismatch+=1
        if [t for t,w in v]!=[t for t,w in expected]: changed_ids+=1
    assert pos==len(raw)
    result=dict(query_rpc_ms=pct(np.array(obs)[:,0]),server_ms=pct(np.array(obs)[:,1]),weight_or_id_differences=mismatch,id_differences=changed_ids)
    print(ds,result,flush=True)
    save(f'cache/{ds}.single',result)
