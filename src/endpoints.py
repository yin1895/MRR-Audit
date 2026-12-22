"""Tight witnesses for two actual MRR failures under *their specific* layouts.
These use source access. They are controls for the less informative scalar model."""
from pathlib import Path
import sys,itertools,csv,hashlib
from fractions import Fraction as Q
import numpy as np
from preflight import tgb_adapters,released,wrap
from repair import reciprocal

def broadcast(B,m):
    N=B*(m+1)-1
    def row(d):
        r=Q(d,d+2)
        # d = 2*k + ties. Replacing two ties with a win + a loss lowers cost.
        minimum=Q(d//2,2)+Q(d%2,3)
        t=min(d,2*m-d)
        maximum=Q((d-t)//2,2)+Q(t,3)
        return Q(B-1,B)*Q(m,m+1)+r/B-minimum/N,Q((B-1)*(m+1),2*N)+maximum/N-r/B
    choices=[row(d) for d in range(2*m+1)]
    modes=[]
    for h in [0,1]:
        d=max(range(len(choices)),key=lambda d:choices[d][h])
        x=np.zeros((B,m+1),'i4')
        x[1:,0]=-2 if h==0 else 2;x[1:,1:]=-1 if h==0 else 1
        t=d%2 if h==0 else min(d,2*m-d);k=(d-t)//2
        x[0,1:]=-1;x[0,1:k+1]=1;x[0,k+1:k+t+1]=0
        modes.append((choices[d][h],x,d))
    return modes

def summed(B,m):
    # At fixed total d, the convex target favors concentrating all losses.
    # Enumerate all full rows and one remaining row, with a rational final value.
    d2=np.arange(2*m+1)
    gain=[]
    for q in range(B):
        val=1-((q*m/(m+1))+(d2/(d2+2)))/B-2/(2+2*m*q+d2)
        d=int(np.argmax(val))
        # Compare every possible d via adjacent differences analytically:
        # f'(x) = 1/(1+qm+x)^2 - 1/[B(1+x)^2] changes from - to + at most once,
        # so the maximum is always one of the two endpoints.
        assert val[d]<=max(val[0],val[-1])+1e-12
        gain.append(1-Q(q*m,B*(m+1))-Q(1,1+q*m))
    gain.append(1-Q(m,m+1)-Q(1,1+B*m))
    q=max(range(B+1),key=gain.__getitem__)
    x=np.zeros((B,m+1),'i4');x[:,0]=1;x[:q,0]=-1
    return gain[q],x,q

def brute():
    # Exhaustive comparison on small instances, including ties across rows.
    for B,m in [(1,1),(1,3),(2,1),(2,2),(3,1)]:
        y=np.array(list(itertools.product(range(5),repeat=B*(m+1))),'i4').reshape(-1,B,m+1)
        p=y[:,:,:1];n=y[:,:,1:]
        d2=(n>p).sum(-1)+(n>=p).sum(-1)
        target=np.mean(2/(2+d2),axis=1)
        z=y.reshape(len(y),-1)
        v=z[:,1:];u=z[:,:1]
        bad=np.mean(1-.5*(v>u)-(v==u)/3,axis=1)
        a,b=broadcast(B,m)
        assert abs((bad-target).max()-float(a[0]))<1e-12
        assert abs((target-bad).max()-float(b[0]))<1e-12
        assert abs((target-2/(2+d2.sum(1))).max()-float(summed(B,m)[0]))<1e-12
    print('small-grid endpoint checks passed')

def main(root):
    brute()
    for line in Path(__file__).with_name('packages.sha256').read_text().splitlines():
        h,p=line.split()
        assert hashlib.sha256((root/'rankv'/p).read_bytes()).hexdigest()==h
    old=released(root,'py-tgb','0.8.0','numpy')
    rows=[]
    for name,m,shapes in [('github',20,[555,577,600]),('software',1000,[265,6,600])]:
        for B in shapes:
            br=dict(tgb_adapters(root,name,B,m))['example-reduction']
            q=wrap(old,B,m)
            for tag,(v,x,d),sgn,fn in zip(['broadcast_over','broadcast_under','summed_under'],
                                       [*broadcast(B,m),summed(B,m)],[1,-1,-1],[br,br,q]):
                source=float(fn(x.ravel()))
                target=float(reciprocal(x).mean())
                err=abs(sgn*(source-target)-float(v))
                assert err<2e-6
                rows.append(dict(data=name,B=B,m=m,case=tag,arg=d,exact=str(v),
                       sharp=float(v),source=source,target=target,witness_discrepancy=err))
                if B==600:print(name,tag,d,float(v),source,target,err)
    with open('endpoints.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main(Path(sys.argv[1]))
