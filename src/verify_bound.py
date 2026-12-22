"""Try to refute the all-score bound. Enumerate exactly even when physical
comparisons reuse the positive, are empty, or use a negative as the positive."""
from itertools import product,combinations_with_replacement
from math import lcm
from fractions import Fraction as Q
from functools import lru_cache
import sys,csv
from pathlib import Path
import numpy as np
from bound import certificate, fixed_certificate,blocks
from rankcheck import Design

def exhaustive(m,maxarity=5):
    B=2;N=2*(m+1)
    ps=np.array([0,m+1]); neg=np.setdiff1d(np.arange(N),ps)
    # Loss L(u)=u/(1+u), measured in exact common units. u takes half steps.
    scale=lcm(*range(1,2*max(maxarity,m)+3))
    lut=np.array([scale*j//(j+2) for j in range(2*max(maxarity,m)+1)],'i8')
    assert scale**2*100<2**62
    left,right,ref=blocks(B,m)
    P=[left,right,ref]
    for j in range(1,m+1):
        for val in [1,0]:
            x=ref.copy();x[:,j]=val;P.append(x)
    for j in range(B):
        x=np.zeros_like(ref);x[:,0]=1;x[j,0]=-1;P.append(x)
    P=np.stack(P).reshape(-1,N)
    # For valid physical units every relevant comparison shares a positive token.
    # Each candidate can lose, tie, or beat it. All 3^(2m) patterns are feasible.
    C=np.zeros((3**(2*m),N),'i8')
    C[:,neg]=np.array(list(product(range(3),repeat=2*m)))
    S=lut[C[:,neg].reshape(-1,B,m).sum(2)]
    t=int(lut[2*m])
    units=bad_roles=legal_roles=tests=0
    tight=positive=0
    for p in range(N):
        cmp=(P>P[:,[p]]).astype(int)*2+(P==P[:,[p]])
        for n in range(maxarity+1):
            for z in combinations_with_replacement(range(N),n):
                units+=1
                loss=lut[cmp[:,z].sum(1)]
                u=int(loss[0]+loss[1])
                rho=int(loss[2])
                scores=loss[3:-B].reshape(m,2)
                G=int((scale//2-5*scores[:,0]+6*scores[:,1]).sum())
                assert G>=0
                a=loss[-B:]-rho
                cap2=2*(G+u)+max(0,3-m)*min(scale,3*rho)
                if p in ps and not set(z).intersection(ps):
                    legal_roles+=1
                    i=int(p!=0)
                    assert a[1-i]==0 and a[i]==lut[2*n]
                    obs=lut[C[:,z].sum(1)]
                    E=int(np.max(np.abs(obs*t-a[i]*S[:,i])))
                    tests+=len(C)
                    assert 2*E<=cap2*t,(m,p,z,u,G,E)
                    if 2*E==cap2*t and E>0:tight+=1
                else:
                    bad_roles+=1
                    # Relax the actual output and the normalized intended losses
                    # independently to [0,1]. This includes every real score vector.
                    ub=max(int(np.maximum(a,0).sum()),scale-int(np.minimum(a,0).sum()))
                    if n==0:ub=0
                    assert 2*ub<=cap2,(m,p,z,u,G,a,cap2,ub)
    print(m,units,bad_roles,legal_roles,tests,tight,flush=True)
    return [B,m,maxarity,units,bad_roles,legal_roles,tests,tight,0]

def rational_callback(units):
    def f(x):
        return sum(w*Q(2,2+sum(2*int(x[z]>x[p])+int(x[z]==x[p]) for z in n)) for w,p,n in units)
    return f

def mixtures(m=3,B=2):
    # Exercise the public routines, including their weight and role calculations.
    d=Design([m]*B)
    C=np.array(list(product(range(3),repeat=d.total)),dtype='i4')
    rng=np.random.default_rng(5221)
    @lru_cache(None)
    def val(p,n):
        pp=C[:,[p]]
        hh=C[:,n]
        return 1/(1+(hh>pp).sum(1)+.5*(hh==pp).sum(1))
    base=[(Q(1,B),i*(m+1),tuple(range(i*(m+1)+1,(i+1)*(m+1)))) for i in range(B)]
    def evaluate(units):return sum(float(w)*val(p,n) for w,p,n in units)
    target=evaluate(base)
    examples={
      'valid':base,
      'cross':[(Q(1,2),0,(5,2,3)),base[1]],
      'duplicate':[(Q(1,2),0,(1,1,3)),base[1]],
      'weight':[(Q(1,3),0,(1,2,3)),(Q(2,3),4,(5,6,7))],
      'width':[(Q(1,2),0,(1,2,3,3)),base[1]],
      'roles':[(Q(1,2),1,(0,2,3)),base[1]],
      'empty':[(Q(1,2),0,()),base[1]]}
    rows=[]
    for i in range(500):
        num=int(rng.integers(1,8))
        part=list(map(int,rng.integers(1,40,num)))
        example=[]
        for r in part:
            p=int(rng.choice(d.start))
            z=list(range(p+1,p+m+1))
            if rng.random()<.43:
                z[int(rng.integers(m))]=int(rng.integers(d.total))
            if rng.random()<.12:z.pop()
            if rng.random()<.1:p=int(rng.integers(d.total))
            if rng.random()<.2:z.append(z[0])
            example.append((Q(r,sum(part)),p,tuple(z)))
        alpha=Q(int(rng.integers(1,10)),100)
        examples['mix'+str(i)]=[(w*(1-alpha),p,n) for w,p,n in base]+[(w*alpha,p,n) for w,p,n in example]
    for name,units in examples.items():
        fn=rational_callback(units)
        b=certificate(fn,B,m)
        v=np.max(abs(evaluate(units)-target))
        isfixed=all(p in d.start and len(n)==m and not set(n).intersection(d.start) for w,p,n in units)
        fix=float(fixed_certificate(fn,B,m)) if isfixed else None
        assert v<=float(b.radius)+1e-12
        if isfixed:
            assert v<=fix+1e-12
            if name in ('valid','cross','duplicate','weight'):assert abs(v-fix)<1e-12
        rows.append([name,len(units),v,float(b.radius),fix,float(b.ownership),float(b.columns),float(b.weight)])
    with open('mixtures.csv','w',newline='') as f:
        o=csv.writer(f);o.writerow(['case','units','max_over_ternary','general','fixed','ordering','columns','mass'])
        o.writerows(rows)
    print('mixtures',len(rows),'ternary vectors each',len(C),flush=True)
if __name__=='__main__':
    rows=[exhaustive(j) for j in range(1,5)]
    with open('local_bound.csv','w',newline='') as f:
        o=csv.writer(f);o.writerow(['B','m','max_opponents','units','invalid_roles','valid_roles','comparisons','tight_nonzero_units','violations'])
        o.writerows(rows)
    mixtures()
