"""Run the same strict-score checker across live reducer adapters.
A pass supports a conditional guarantee only where the model in README.md applies."""
from pathlib import Path
import sys,time,hashlib,csv
from dataclasses import asdict
from fractions import Fraction as Q
import numpy as np
from robust import check
from preflight import released,wrap,tgb_adapters
from repair import unpack,reciprocal
from cross import cases

def run(root):
    for line in Path(__file__).with_name('packages.sha256').read_text().splitlines():
        h,p=line.split()
        assert hashlib.sha256((root/'rankv'/p).read_bytes()).hexdigest()==h
    rows=[]
    def test(name,B,m,path,fn,eps,assumed):
        tic=time.perf_counter()
        a=check(fn,B,m,eps,20,4702)
        rows.append(dict(name=name,B=B,m=m,path=path,eps=float(eps),**asdict(a),
                         time_s=round(time.perf_counter()-tic,4),interpretation=assumed))
        print(name,B,path,a.passed,a.calls,a.key,round(a.largest_error,10),flush=True)
    short=Q(1,2_000_000)
    def fast64(B,m):
        return lambda z:float(reciprocal(unpack(z.reshape(B,m+1).T.ravel(),B,m)).mean())
    for name,m,shapes in [('github',20,[555,577,600]),('software',1000,[265,6,600])]:
        for B in shapes:
            paths=dict(tgb_adapters(root,name,B,m))
            test(name,B,m,'fp64-ref',fast64(B,m),Q(B+5,2**53-B-5),'relative-to-absolute fp64 bound')
            test(name,B,m,'repaired',paths['repaired'],short,'per-call eps sensitivity')
            test(name,B,m,'v080',wrap(released(root,'py-tgb','0.8.0','numpy'),B,m),short,'witness')
            for path in ('example-reduction','ownership-only','width-only'):
                if path in paths:test(name,B,m,path,paths[path],short,'witness only')
    for name,kind,tie,fn in cases(root,11,20):
        test(name,11,20,kind,lambda x:fn(x.reshape(11,21)),short,
                 'strict only, ties outside' if tie=='sort' else 'per-call eps sensitivity')
    with open('robust_bench.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:
        if r['path'] in ('fp64-ref','repaired','filtered-target-only'):assert r['passed']
        if r['path'] in ('v080','example-reduction','ownership-only','width-only','unfiltered','WikiKG-Valid'):
            assert not r['passed']
if __name__=='__main__':run(Path(sys.argv[1]))
