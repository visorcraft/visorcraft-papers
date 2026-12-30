from common import *
import socket, subprocess, threading, tempfile
class Study(Mongrel):
    def start(self, reopen):
        ds=self.D['name']
        with socket.socket() as s:
            s.bind(('127.0.0.1',0))
            self.port=s.getsockname()[1]
        c=dict(path=self.dir+'/db',vec=f'{R2}/data/{ds}.f32',text=f'{R2}/data/{ds}.txt.json',
               port=self.port,n=self.D['n'],users=self.users,rls=bool(self.users),sparse='bm25')
        c.update(self.cfg)
        self.log=open(self.dir+'/adapter.log','a')
        self.p=subprocess.Popen([str(ROOT/'cargo_target/release/study_adapter'),json.dumps(c)],stdout=subprocess.PIPE,stderr=self.log,text=True)
        assert self.p.stdout.readline().startswith('READY'),Path(self.log.name).read_text()[-800:]

def collect(ds,tag,requests,scope=False,**options):
    p=f'cache/{ds}.{tag}.pkl'
    if Path(p).exists(): return
    d=data(ds)
    n=d['n']
    own,ev=layout(d,0) if scope else ({i:'all' for i in range(n)},[(q,None,'100') for q in range(len(d['qrels']))])
    obj={'ev':ev,'own':own,'ms':{},'lists':{}}
    # Use a private database directory for each run.
    with tempfile.TemporaryDirectory(dir=HERE/'cache') as tmp:
        class Local(Study):
            def __init__(self):
                self.dir=tmp
                self.D=d
                self.cfg=options
                self.users=sorted({a for _,a,_ in ev if a})
                self.conns=[]
                self.tl=threading.local()
                self.start(False)
        s=Local()
        try:
            t=time.time()
            s.load([(i,0,i,own[i]) for i in range(n)])
            obj['load']=time.time()-t
            print(ds,tag,'load',obj['load'],flush=True)
            for name,leg,k,ck,constant in requests:
                rows=[]; elapsed=[]
                for q,a,_ in ev[:20]+ev:
                    r=s.rpc(op='search',acl=a,vec=2*n+q,k=k,ck=ck,leg=leg,constant=constant)
                    assert all(h[2]==own[h[0]] and (not a or a==h[2]) for h in r['hits'])
                    rows.append([(h[0],h[4]) for h in r['hits']])
                    elapsed.append(r['us']/1000)
                obj['lists'][name]=rows[20:]
                obj['ms'][name]=elapsed[20:]
                print(ds,tag,name,round(np.mean([metrics([h[0] for h in row],d['qrels'][q])[0] for row,(q,_,_) in zip(rows[20:],ev)]),6),np.percentile(elapsed[20:],[50,95]),flush=True)
        finally:
            s.close()
    save(p,obj)
if __name__=='__main__':
    for ds in sets:
        collect(ds,'base',[('rrf60','hybrid',10,50,60),('bm','sparse',100,100,60),('dense','dense',100,100,60),('d10','dense',10,10,60),('bm10','sparse',10,10,60)],tokens=str(HERE/f'cache/{ds}.tokens'))
    collect(sets[0],'scope',[('rrf60','hybrid',10,50,60),('bm','sparse',50,50,60),('dense','dense',50,50,60)],True)
