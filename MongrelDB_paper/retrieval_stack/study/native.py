from shortlist import *
def run(ds,scoped):
    tag='rls' if scoped else 'native'
    reqs=[('fair','hybrid',10,50,1),('sparse10','learned',10,10,60)]
    for k in (20,50,100):
        reqs.extend([(f'timing{k}','triple',10,k,60),(f'lists{k}','triple',3*k,k,60)])
    collect(ds,tag,reqs,scoped,sparse=str(HERE/f'cache/{ds}.chosen.sparse'),triple=True)
if __name__=='__main__':
    for ds in sets: run(ds,False)
    run(sets[0],True)
