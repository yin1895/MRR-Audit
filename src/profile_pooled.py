"""Mirror the public reduction on every shape, keeping evidence and assumptions separate."""
import sys,time,hashlib,csv
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as Q
from preflight import tgb_adapters,released,wrap
from pair_bound import audit

def row(data,B,m,tag,fn,k):
    tick=time.perf_counter()
    eps=Q(1,2_000_000)
    a=audit(fn,B,m,eps=eps,K=k)
    d=dict(data=data,B=B,m=m,path=tag,eps=float(eps))
    d.update({j:float(v) if isinstance(v,Q) else v for j,v in asdict(a).items()})
    d['seconds']=round(time.perf_counter()-tick,2)
    if not k:
        for key in ['gamma','order_ratio','column_ratio','split_ratio','row_ratio','exact_wiring']:
            d[key]=''
    print(data,B,m,tag,d['observed_max'],d['radius'],d['exact_wiring'],d['column_ratio'],d['seconds'],flush=True)
    return d

def main(root):
    for line in Path(__file__).with_name('packages.sha256').read_text().splitlines():
        sha,p=line.split()
        assert hashlib.sha256((root/'rankv'/p).read_bytes()).hexdigest()==sha
    old=released(root,'py-tgb','0.8.0','numpy')
    out=[]
    for name,m,shapes in [('github',20,[555,577,600]),('software',1000,[265,6,600])]:
        for B in shapes:
            fns=dict(tgb_adapters(root,name,B,m))
            out.append(row(name,B,m,'repaired',fns['repaired'],B))
            # The 0.8.0 test uses the correct shape on the old evaluator.
            # It collapses all comparisons to a single reciprocal per batch.
            out.append(row(name,B,m,'py-tgb-0.8.0',wrap(old,B,m),B))
            if B==600:
                # Reusing example lines downstream of a correct score layout. The
                # actual number of broadcast rows exceeds B: no bounded-K shortcut.
                out.append(row(name,B,m,'example-reduction',fns['example-reduction'],0))
    with open('pooled.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
    for d in out:
        if d['path']=='repaired':
            assert d['observed_max']<=d['eps'] and d['exact_wiring']
        else:assert d['witness']>.1 and not d['exact_wiring']
if __name__=='__main__':main(Path(sys.argv[1]))
