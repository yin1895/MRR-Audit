"""Quantify the possible effect of reusing the tested evaluator for other score vectors.
Profiles refer to a fixed tensor shape, and here isolate the final reduction only.
"""
from preflight import *
from bound import certificate,fixed_certificate
from fractions import Fraction as Q

def tight_gap(fn,B,m):
    # Only the first positive wins. All other positives strictly lose.
    x=np.zeros((B,m+1),'i4')
    x[:,0]=-1;x[0,0]=1
    return abs(float(fn(x.ravel()))-(1+(B-1)/(1+m))/B)

def run(root):
    rows=[]
    eps=Q(1,2000000)
    for name,m,shapes in [('github',20,[555,577,600]),('software',1000,[265,6,600])]:
        for B in shapes:
            paths=dict(tgb_adapters(root,name,B,m))
            for tag in ['example-reduction','repaired']:
                fn=paths[tag]
                t=time.perf_counter()
                witness=tight_gap(fn,B,m)
                # Bound only the pure reducer, on a semantically correct packed score stream.
                # Under an unknown error per scalar <= eps this is a sensitivity analysis.
                b=certificate(fn,B,m,eps=eps)
                sketch=certificate(fn,B,m,eps=eps,rounds=64,seed=123) if name=='github' or B==600 else None
                r=dict(data=name,shape=B,m=m,path=tag,eps=float(eps),
                       lower=max(float(b.witness),max(0,witness-float(eps))),
                       upper=float(b.radius),ownership=float(b.ownership),
                       columns=float(b.columns),weights=float(b.weight),
                       slack=float(b.slack),calls=b.calls,
                       signed_upper=float(sketch.radius) if sketch else None,
                       signed_calls=sketch.calls if sketch else None,
                       signed_failure=float(sketch.miss) if sketch else None,
                       seconds=round(time.perf_counter()-t,3))
                if tag=='repaired':
                    r['fixed_width_upper']=float(fixed_certificate(fn,B,m,eps=eps))
                    assert r['lower']==0 and r['upper']<.01
                else:assert r['lower']>.8 and r['upper']==1
                print(name,B,tag,round(r['lower'],6),round(r['upper'],6),r['seconds'],flush=True)
                rows.append(r)
    pd.DataFrame(rows).to_csv('radii.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]))
