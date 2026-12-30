from common import *
import subprocess
dst=HERE/'adapter/src/bin'
dst.mkdir(exist_ok=True)
(dst/'graph.rs').write_text(Path('graph.rs').read_text())
env=dict(os.environ,CARGO_TARGET_DIR=str(ROOT/'cargo_target'),CARGO_NET_OFFLINE='true')
subprocess.run(['cargo','build','--release','--bin','graph'],cwd='adapter',env=env,check=True)
for m,efc in [(16,100),(16,300),(32,100)]:
    for ds in sets:
        p=Path(f'cache/{ds}.{m}.{efc}.graph')
        if p.exists() and 'unreachable' in read(p): continue
        d=data(ds)
        r=json.loads(subprocess.check_output([ROOT/'cargo_target/release/graph',f'{R2}/data/{ds}.f32',str(d['n']),str(m),str(efc)]))
        save(p,r)
        print(ds,m,efc,r['reachable'],r['build_s'],flush=True)
