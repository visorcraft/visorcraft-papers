from common import *
import subprocess
if __name__=='__main__':
    dest=HERE/'adapter/src/bin'
    dest.mkdir(exist_ok=True)
    (dest/'sparse.rs').write_text(Path('sparse.rs').read_text())
    env=dict(os.environ,CARGO_TARGET_DIR=str(ROOT/'cargo_target'),CARGO_NET_OFFLINE='true')
    subprocess.run(['cargo','build','--release','--bin','sparse'],cwd='adapter',env=env,check=True)
    for ds in sets:
        d=data(ds)
        for m in models:
            src=f'cache/{ds}.{m}.sparse'
            if Path(src+'.pkl').exists(): continue
            obj={}
            with subprocess.Popen([ROOT/'cargo_target/release/sparse',src,str(d['n'])],stdout=subprocess.PIPE) as proc:
                for line in proc.stdout:
                    a=json.loads(line)
                    obj[a['dc'],a['qc']]=a
                    print(ds,m,a['dc'],a['qc'],round(np.mean([metrics([h[0] for h in l],r)[0] for l,r in zip(a['lists'],d['qrels'])]),5),round(np.median(a['ms']),3),int(np.mean(a['postings'])),flush=True)
            assert proc.returncode==0 and len(obj)==16
            save(src+'.pkl',obj)
