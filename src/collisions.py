"""Independent no-training sanity check for any model using directed sampled
edge histories alone. The bound concerns correctly paired candidates, not published runs."""
from trace import *
import csv
def check(root,name):
    a=edges(root,name)
    start=test(a);neg=candidates(root,name,a);x=a[start:]
    # i-th strictly prior outgoing edge is present iff its original time predates q.
    N=int(a[:,1:3].max())+1
    first=np.full(N,2**31-1,'i4')
    np.minimum.at(first,a[:,1],a[:,0])
    counts=np.bincount(a[:,1],minlength=N)
    # Compute the second time via stable first-occurrence order.
    order=np.argsort(a[:,1],kind='stable')
    ptr=np.r_[0,counts.cumsum()]
    second=np.full_like(first,2**31-1)
    ix=np.flatnonzero(counts>=2)
    second[ix]=a[order[ptr[ix]+1],0]
    m=neg.shape[1]
    H=np.r_[0.,np.cumsum(1./np.arange(1,m+2))]
    for mode in ['no-outgoing-anywhere','strict-past','first-skipped-anywhere','first-skipped-strict']:
        same=np.empty(len(neg),'i4');empty=np.empty(len(neg),bool)
        key=second if 'skipped' in mode else first
        for i in range(0,len(neg),2048):
            B=slice(i,i+2048)
            t=x[B,0] if 'anywhere' not in mode else np.full(len(x[B]),int(a[-1,0])+1)
            empty[B]=key[x[B,2]]>=t
            same[B]=np.where(empty[B],1+(key[neg[B]]>=t[:,None]).sum(1),1)
        rr_cap=2./(same+1)
        ans=dict(data=name,protocol=mode,queries=len(x),m=m,empty=int(empty.sum()),
            forced_ties=int((same>1).sum()),tied_negatives=int((same-1).sum()),
            max_deterministic=float(np.mean(rr_cap)),max_exchangeable_expectation=np.mean(H[same]/same))
        print(ans,flush=True)
        yield ans
if __name__=='__main__':
    root=Path(sys.argv[1])
    with open('collision_caps.csv','w',newline='') as f:
        out=None
        for n in ('software','github'):
            for r in check(root,n):
                if out is None:
                    out=csv.DictWriter(f,list(r));out.writeheader()
                out.writerow(r);f.flush()
