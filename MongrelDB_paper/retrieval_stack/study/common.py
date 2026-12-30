from pathlib import Path
import os, sys, time, json, pickle
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(HERE)
os.environ['FV_ROOT'] = str(ROOT/'dev')
sys.path[:0] = [str(ROOT/'round2/code'), str(ROOT/'models')]
from mclient import MC
from sys2 import corpus, Mongrel, R2
# Load only the helper definitions, never the benchmark driver.
exec((ROOT/'round2/code/hybrid.py').read_text().split('system, ds, seed, mode =')[0])
sets = ('fiqadev','scifactdev','nfcorpusdev')
models = ('os_v2','os_doc_v2','granite_sparse')
def data(ds):
    assert ds in sets
    return corpus(ds)
def save(path, obj):
    p = Path(path)
    tmp = p.with_suffix('.tmp')
    tmp.write_bytes(pickle.dumps(obj,protocol=5))
    tmp.replace(p)
def read(path):
    return pickle.loads(Path(path).read_bytes())
def small_batches(c,ds,m,p):
    import struct
    start=time.perf_counter()
    text=json.loads(Path(f'{R2}/data/{ds}.txt.json').read_bytes())
    n=data(ds)['n']
    assert text==data(ds)['texts']
    def encode(mode,seq):
        a=[None]*len(seq)
        order=sorted(range(len(seq)),key=lambda i:len(seq[i]))
        for j in range(0,len(seq),16):
            batch=order[j:j+16]
            r=c(op='sparse',model=m,mode=mode,texts=[seq[i] for i in batch])
            for i,v in zip(batch,r['vecs']):
                a[i]=struct.pack('<I',len(v))+b''.join(struct.pack('<If',*t) for t in v)
        return b''.join(a)
    docs=encode('doc',text[:n])
    p.write_bytes(docs+docs+encode('query',text[2*n:]))
    return dict(ms=(time.perf_counter()-start)*1000, batch=16)
if __name__ == '__main__':
    c = MC()
    print(c(op='info')['device'])
    for m in models:
        for ds in sets:
            p = HERE/f'cache/{ds}.{m}.sparse'
            if p.exists(): continue
            print(ds,m,time.ctime(),flush=True)
            r = small_batches(c,ds,m,p) if m=='granite_sparse' else c(op='encode_file',model=m,src=f'{R2}/data/{ds}.txt.json',n=data(ds)['n'],out=str(p))
            print(r, p.stat().st_size,flush=True)
            save(str(p)+'.time',r)
