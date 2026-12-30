from rerank import *
selected='ce_bge_base'
depth=20
for ds,tag in [(s,'native') for s in sets]+[(sets[0],'rls')]:
    path=f'cache/{ds}.{tag}.{dp}.{selected}.logits'
    if tag=='native':
        r=read(path)
        if len(r[depth][1])==64:
            save(path+'.sample',r[depth])
            del r[depth]
            save(path,r)
    generate(ds,selected,tag,(depth,))
    if tag=='native':
        score(ds)
    else:
        score(ds,tag,(selected,),(depth,))
