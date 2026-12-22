"""Quick source regression, no graph data or training.
Run sources.py CACHE first. Add --benchmark to reproduce README.md.
"""
from pathlib import Path
from fractions import Fraction as Q
import argparse
import csv
import time
import numpy as np
import torch
from audit_mrr import smoke,randomized
from preflight import tgb_adapters
from repair import reciprocal

def source(cache,tag,B,m):
    paths=dict(tgb_adapters(cache,tag,B,m))
    return paths['example-reduction'],paths['repaired']

def demo(cache,tag,B,m):
    example,correct=source(cache,tag,B,m)
    x=np.zeros((B,m+1),dtype='f4')
    for title,fn in [('example',example),('aligned',correct)]:
        suite=smoke(fn,B,m,5e-7)
        bad=[p.name for p in suite if not p.passed]
        assert bool(bad)==(title=='example')
        score=fn(x)
        expect=2/3 if title=='example' else 2/(m+2)
        assert abs(score-expect)<5e-7
        print(f'{tag}, {B} x {m+1}, {title}, all tied {score:.8f}, failed {bad}')
    # The same inputs also expose the column floor in a strict loss.
    x[:,0]=-1
    assert example(x)>=.5-5e-7 and abs(correct(x)-1/(m+1))<5e-7

def benchmark(cache,tag,m):
    B=600
    fail,passed=source(cache,tag,B,m)
    rng=np.random.default_rng(1331)
    scores=rng.integers(-128,129,size=(B,m+1)).astype('f4')
    def direct(x):return float(reciprocal(x).mean())
    assert abs(direct(scores)-passed(scores))<5e-7
    e=Q(1,2000000)
    e64=Q(B+5,2**53-B-5)
    def quick(fn,p):
        report=smoke(fn,B,m,e)
        assert all(r.passed for r in report)==p
    def longer(fn,eps,calls):
        report=randomized(fn,B,m,eps,seed=4702)
        assert report.passed and report.calls==calls
    calls=763 if m==1000 else 63
    tasks=[
        ('recount',lambda:direct(scores),0,64),
        ('aligned',lambda:passed(scores),1,64),
        ('smoke-example',lambda:quick(fail,False),5,3),
        ('smoke-aligned',lambda:quick(passed,True),5,3),
        ('bounded-aligned',lambda:longer(passed,e,calls),calls,1),
        ('bounded-reference',lambda:longer(direct,e64,63),63,1),
    ]
    out=[]
    for j in range(-1,5):
        for idx in rng.permutation(len(tasks)):
            key,fn,count,loops=tasks[idx]
            runs=loops if j>=0 else 1
            start=time.perf_counter()
            for _ in range(runs):fn()
            per=(time.perf_counter()-start)/runs
            if j>=0:
                out.append(dict(data=tag,B=B,m=m,block=j,path=key,calls=count,repetitions=runs,seconds=per))
        print(tag,'block',j,flush=True)
    for key,_,_,_ in tasks:
        v=[r['seconds'] for r in out if r['path']==key]
        print(tag,key,round(np.median(v)*1000,4),'ms')
    return out

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('cache',type=Path)
    arg.add_argument('--benchmark',type=Path,help='CSV output in a new location')
    a=arg.parse_args()
    torch.set_num_threads(2)
    rows=[]
    for tag,m in [('github',20),('software',1000)]:
        for B in (11,600):demo(a.cache,tag,B,m)
        if a.benchmark:rows+=benchmark(a.cache,tag,m)
    if a.benchmark:
        with a.benchmark.open('x',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
            w.writerows(sorted(rows,key=lambda r:(r['data'],r['path'],r['block'])))
