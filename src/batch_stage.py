"""Integer arithmetic for the same sharp count bound with original batch boundaries."""
import csv,sys,math
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
from batching import intervals

class IntegerBound:
    def __init__(self,m):
        self.d=math.lcm(*range(1,m+3))
        self.gain=[0]+[(k-1)*(self.d//(k+1)) for k in range(1,m+2)]
    def lower(self,counts,score,eta):
        n=sum(counts.values())
        # Relative to 1, each group of size k incurs a loss (k-1)/(k+1).
        # To reach the scalar lower endpoint forgive the largest such losses first.
        d=self.d
        gap=math.ceil((Q(score)-Q(eta))*n*d)-n*d+sum(self.gain[k]*c for k,c in counts.items())
        lower=0
        for k in sorted(counts,reverse=True):
            if gap<=0:break
            cost=self.gain[k]
            if cost==0:raise ValueError('infeasible scalar')
            take=min(counts[k],(gap+cost-1)//cost)
            lower+=take;gap-=take*cost
        if gap>0:raise ValueError('infeasible threshold')
        return lower

def build(root,name):
    from trace import edges,candidates,test
    a=edges(root,name);lo=test(a);z=candidates(root,name,a)
    first=np.full(int(a[:,1:3].max())+1,np.iinfo('i4').max,dtype='i4')
    np.minimum.at(first,a[:,1],a[:,0])
    mat=[]
    for l,h in intervals(lo,len(a),600):
        y=a[l:h];t=y[:,0]
        n=1+(first[y[:,2]]>=t)*(first[z[l-lo:h-lo]]>=t[:,None]).sum(1)
        mat.append(np.bincount(n,minlength=z.shape[1]+2))
    np.savez_compressed('group_sizes_'+name+'.npz',queries=np.asarray(mat,dtype='int16'))

def rows(f):
    with open(f,newline='') as h:return list(csv.DictReader(h))

def compute(partial=False,write=True):
    out=[];p=rows('pooled.csv')
    for name in ('software','github'):
        with np.load('group_sizes_'+name+'.npz',allow_pickle=False) as f:
            mat=f['queries'].astype('int64')
        q=mat.sum(1)
        assert mat.min()>=0 and not mat[:,0].any() and q.max()==600
        assert np.array_equal(mat.sum(0)[1:],[int(r['queries']) for r in rows('role_hist.csv') if r['data']==name])
        ib=IntegerBound(mat.shape[1]-2)
        groups=[{int(k):int(h[k]) for k in np.flatnonzero(h)} for h in mat]
        rad={int(r['B']):r for r in p if r['path']=='repaired' and r['data']==name}
        for seed in (123,124,125):
            f=Path(f'native_{name}_{seed}.csv')
            if partial and not f.exists():continue
            a=rows(f)
            assert np.array_equal(q,[int(r['n']) for r in a])
            for mode in ('unknown','equal'):
                ct=[];num=[];den=[]
                for n,r,h in zip(q,a,groups):
                    t=rad[n];s=float(r['aligned'])
                    assert t['exact_wiring']=='True'
                    eta=(float(t['gamma']) if mode=='equal' else float(t['radius'])+float(t['eps']))+1e-13
                    b=ib.lower(h,s,eta)
                    assert b<=int(r['rows_over_local_cap'])
                    ct.append(b);num.append(s);den.append(eta)
                totals={int(i):int(k) for i,k in enumerate(mat.sum(0)) if k}
                full=ib.lower(totals,float(np.average(num,weights=q)),float(np.average(den,weights=q))+1e-11)
                assert sum(ct)>=full
                row=dict(data=name,seed=seed,contract=mode,n=int(q.sum()),batches=len(a),
                         global_lower=full,batch_lower=sum(ct),positive_batches=sum(t>0 for t in ct),
                         direct=sum(int(r['rows_over_local_cap']) for r in a))
                out.append(row)
                if write:print(row)
    if not partial and write:
        assert len(out)==12
        with open('batch_stage.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    return out

if __name__=='__main__':
    if '--build' in sys.argv:
        for name in ('software','github'):build(Path(sys.argv[1]),name)
    compute(partial='--partial' in sys.argv)
