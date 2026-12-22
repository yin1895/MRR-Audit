"""Exercise released metric implementations and the current public example connection."""
from pathlib import Path
import os,time,sys,hashlib,csv
import numpy as np,pandas as pd,torch
from bridge import select,Bridge
from rankcheck import Design,scalar_reference
from packages import VERSIONS

def released(root,pkg,ver,backend):
    src=root/'rankv'/(pkg+'-'+ver)/'evaluate.py'
    ns=dict(__file__=str(src),pd=pd,os=os,np=np,torch=torch,DATA_EVAL_METRIC_DICT={'tgbl-wiki':'mrr'})
    select(src,['Evaluator'],ns)
    evaluator=ns['Evaluator']('tgbl-wiki' if pkg=='py-tgb' else 'ogbl-citation2')
    def reduce(p,n):
        if backend=='torch':p,n=torch.from_numpy(p.copy()),torch.from_numpy(n.copy())
        result=evaluator.eval(dict(y_pred_pos=p,y_pred_neg=n,eval_metric=['mrr']))
        return result['mrr'] if pkg=='py-tgb' else result['mrr_list'].mean().item()
    return reduce

def wrap(fn,B,m):
    def call(x):
        a=x.reshape(B,m+1).astype('f4')
        return fn(a[:,0],a[:,1:])
    return call

def tgb_adapters(root,name,B,m):
    ref=Bridge(root,name)
    def actual(x):
        a=x.reshape(B,m+1).astype('f4')
        stream=torch.from_numpy(a.T.ravel()[:,None])
        return ref.wrap(stream)[0]
    def candidate_only(x):
        a=x.reshape(B,m+1).astype('f4')
        # Scalar score follows the *candidate* and no longer its original row.
        return ref.aligned(a[:,0],a[:,1:].ravel().reshape(m,B).T)
    def arity_only(x):
        a=x.reshape(B,m+1).astype('f4')
        roots=np.r_[np.zeros(B,'f4'),a.T.ravel()]
        q=len(roots)//(2+ref.fixed_k)
        y=roots[q:q*(ref.fixed_k+2)]
        return ref.aligned(y[:q],y[q:].reshape(ref.fixed_k,q).T)
    def fixed(x):
        a=x.reshape(B,m+1).astype('f4')
        packed=a.T.ravel().reshape(m+1,B)
        return ref.aligned(packed[0],packed[1:].T)
    yield 'example-reduction',actual
    yield 'ownership-only',candidate_only
    if m!=ref.fixed_k:yield 'width-only',arity_only
    yield 'repaired',fixed

def examine(name,fn,B,m,mode='deterministic',all_tests=False):
    d=Design([m]*B)
    tol=5e-7
    tic=time.perf_counter()
    rep=d.audit(fn,mode,atol=tol,stop=not all_tests)
    timing=time.perf_counter()-tic
    gap,first,expected,observed=0.,'pass','',''
    if rep.failures:
        e=rep.failures[0]
        gap=e.error;first=e.check;expected=float(e.expected);observed=e.obtained
    row=dict(path=name,queries=B,m=m,strategy=mode,status='pass' if rep.ok else (
        'exception' if not np.isfinite(gap) else 'mismatch'),calls=rep.calls,
        first=first,expected=expected,observed=observed,seconds=round(timing,5))
    print(name,first,observed,rep.calls)
    return row

def main(root):
    for line in Path(__file__).with_name('packages.sha256').read_text().splitlines():
        sha,p=line.split()
        assert hashlib.sha256((root/'rankv'/p).read_bytes()).hexdigest()==sha
    rows=[]
    for pkg,ver in VERSIONS:
        for backend in ['numpy','torch']:
            fn=released(root,pkg,ver,backend)
            B,m=13,20
            p=f'{pkg}-{ver}-{backend}'
            rows.append(examine(p,wrap(fn,B,m),B,m))
    for name,m in [('github',20),('software',1000)]:
        for B in [19,600]:
            for stage,fn in tgb_adapters(root,name,B,m):
                p=f'{name}-{stage}'
                rows.append(examine(p,fn,B,m))
                rows.append(examine(p,fn,B,m,'randomized'))
    pd.DataFrame(rows).to_csv('preflight.csv',index=False)
if __name__=='__main__':main(Path(sys.argv[1]))
