from common import *
import re
def results(part):
    records=[read(f'cache/{ds}.{part}.scores')[0] for ds in sets]
    return {name:np.array([r[name].mean() for r in records]) for name in records[0]}
if __name__=='__main__':
    z=results(sys.argv[1])
    for key in sys.argv[2:]:
        group=sorted([k for k in z if re.search(key,k)],key=lambda k:-np.mean(z[k]))
        for k in group[:25]:
            print(k,np.round(z[k],5),round(np.mean(z[k]),6))
