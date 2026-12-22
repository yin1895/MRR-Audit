"""Role averaging upper bound, with complete frequency tables for offline verification."""
from pathlib import Path
import csv,sys
import numpy as np
from trace import edges,test,candidates

def hist(root,tag):
    a=edges(root,tag);x=a[test(a):];z=candidates(root,tag,a)
    first=np.full(int(a[:,1:3].max())+1,np.iinfo('i4').max,dtype='i4')
    np.minimum.at(first,a[:,1],a[:,0])
    h=np.zeros(z.shape[1]+2,'i8')
    for l in range(0,len(x),2048):
        t=x[l:l+2048,0]; y=x[l:l+2048,2]
        k=1+(first[y]>=t)*(first[z[l:l+2048]]>=t[:,None]).sum(1)
        h+=np.bincount(k,minlength=len(h))
    return h

def run(root):
    with open('thgl_coverage.csv',newline='') as f:
        tasks=list(csv.DictReader(f))
    detail=[];summary=[]
    for row in tasks:
        tag=row['data']
        h=hist(root,tag)
        q=int(row['queries']);m=int(row['m']);edge=float(row['edge'])
        assert h.sum()==q and len(h)==m+2 and h[2:].sum()==int(row['queries_forced_tied'])
        for i,n in enumerate(h):
            if i:detail.append(dict(data=tag,k=i,queries=n))
        d=np.arange(1,len(h))
        vec=np.asarray([2/(d+1),np.cumsum(1./d)/d])
        tie,exchange=vec@h[1:]/q
        assert abs(tie-float(row['cap']))<1e-12 and exchange>=tie-1e-12
        s=dict(data=tag,queries=q,tie_ceiling=tie,exchange_ceiling=exchange,edge=edge,
               forces_in_expectation=bool(exchange+.0001<edge<.5-.0001))
        print(s,flush=True);summary.append(s)
    for name,rows in [('role_hist',detail),('role_caps',summary)]:
        with open(name+'.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run(Path(sys.argv[1]))
