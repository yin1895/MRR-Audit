"""Version control for the two EdgeBank paths. See README.md."""
from pathlib import Path
from typing import Union
import csv,sys,math,warnings,hashlib
import numpy as np
import torch
from torch import Tensor
from bridge import select,quoted
from sources import check
from trace import edges,test,candidates
from batching import intervals

REV='6c5a94a75a07a3d74171b41b1f7f7e6d0a7e5c91'
def load(root):
    import requests
    base=root/'edgeHistory'
    records=Path(__file__).with_name('history.sha256').read_text().splitlines()
    assert len(records)==8
    for line in records:
        h,rel=line.split()
        f=base/rel
        if not f.exists():
            f.parent.mkdir(parents=True,exist_ok=True)
            r=requests.get(f'https://raw.githubusercontent.com/shenyangHuang/TGB/{REV}/{rel}',timeout=40)
            r.raise_for_status()
            f.write_bytes(r.content)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    return base

def execute(root,name,a,lo,z):
    src=load(root)
    code=src/f'examples/linkproppred/thgl-{name}/edgebank.py'
    assert 'default=200)' in code.read_text() and "default='unlimited'" in code.read_text()
    current=check(root)
    rel=f'examples/linkproppred/thgl-{name}/sthn.py'
    assert (src/rel).read_bytes()==(current/rel).read_bytes()
    ns=dict(np=np,warnings=warnings,math=math,print=lambda *a:None,tqdm=lambda x:x,
            BATCH_SIZE=200,metric='mrr',torch=torch,Tensor=Tensor,Union=Union,
            DATA_EVAL_METRIC_DICT={'thgl-'+name:'mrr'})
    select(src/'modules/edgebank_predictor.py',['EdgeBankPredictor'],ns)
    select(code,['test'],ns)
    select(src/'tgb/linkproppred/thg_negative_sampler.py',['THGNegativeEdgeSampler'],ns)
    select(src/'tgb/linkproppred/evaluate.py',['Evaluator'],ns)
    evaluator=ns['Evaluator']('thgl-'+name)
    sampler=ns['THGNegativeEdgeSampler'].__new__(ns['THGNegativeEdgeSampler'])
    # Same scalar staging as the pinned STHN caller, now with the old evaluator.
    pred=torch.zeros(11*(1+z.shape[1]),1)
    ns['evaluator']=evaluator
    early=dict(perf_list=[],pred=pred)
    exec(quoted(src/rel,314,319),ns,early)
    assert abs(float(early['perf_list'][0])-2/3)<1e-6
    class Stream:
        pos=0
        def query_batch(self,src,dst,ts,kind,split_mode):
            l=self.pos;self.pos+=len(src)
            assert np.array_equal(a[lo+l:lo+self.pos],np.column_stack((ts,src,dst,kind)))
            sampler.eval_set={split_mode:{key:n for key,n in zip(zip(ts,src,kind),z[l:self.pos])}}
            return sampler.query_batch(src,dst,ts,kind,split_mode)
    logs=np.empty(len(z),dtype=np.float32)
    class Capture:
        row=0
        def eval(self,d):
            r=evaluator.eval(d)
            logs[self.row]=r['mrr'];self.row+=1
            if self.row==1 or self.row%200000==0:print(name,self.row,len(z),flush=True)
            return r
    obj=Capture();ns['evaluator']=obj;pair=Stream()
    t,u,v,r=a.T
    ns['edgebank']=ns['EdgeBankPredictor'](u[:lo],v[:lo],t[:lo],memory_mode='unlimited')
    data=dict(sources=u,destinations=v,timestamps=t,edge_type=r)
    mrr=ns['test'](data,slice(lo,None),pair,'test')
    assert obj.row==pair.pos==len(z)
    assert abs(logs.mean(dtype='f8')-mrr)<2e-6
    return logs,mrr,float(early['perf_list'][0])

def compare(root,name):
    a=edges(root,name);lo=test(a);z=candidates(root,name,a)
    logs,native,tie=execute(root,name,a,lo,z)
    t,u,v,_=a.T
    n=int(a[:,1:3].max())+1
    keys,ix=np.unique(u.astype('i8')*n+v,return_index=True)
    times=t[ix]
    rows=[]
    for l,h in intervals(lo,len(a),600):
        xy=u[l:h,None].astype('i8')*n+np.column_stack([v[l:h],z[l-lo:h-lo]])
        loc=np.minimum(np.searchsorted(keys,xy),len(keys)-1)
        valid=(keys[loc]==xy)
        boundary=lo+((np.arange(l,h)-lo)//200)*200
        seen=valid&(ix[loc]<boundary[:,None])
        prior=valid&(times[loc]<t[l:h,None])
        def rr(hits):
            return 2./(2+hits[:,1:].sum(1)+(~hits[:,0])*z.shape[1])
        x=rr(seen);y=rr(prior)
        assert np.array_equal(x.astype('f4'),logs[l-lo:h-lo])
        rows.append(dict(data=name,start=l,n=h-l,old=x.mean(),current=y.mean(),early=int((seen&~prior).sum()),
                       late=int((~seen&prior).sum()),changed=int((x!=y).sum()),increased=int((x<y).sum()),
                       decreased=int((x>y).sum()),any_window_change=int((seen!=prior).any(1).sum())))
    out('history_'+name+'.csv',rows)
    def total(k):return sum(d[k] for d in rows)
    def mean(k):return sum(d[k]*d['n'] for d in rows)/len(z)
    with open('edge_verify.csv') as f:now=next(t for t in csv.DictReader(f) if t['data']==name)
    assert abs(mean('current')-float(now['reference']))<1e-11
    rep=dict(data=name,queries=total('n'),before200=mean('old'),old_run=native,
            current=mean('current'),delta=mean('current')-mean('old'),same_time_first=total('early'),
            delayed=total('late'),any_changed=total('any_window_change'),improved=total('increased'),
            worsened=total('decreased'),changed=total('changed'),caller_identical=True,early_tie_mrr=tie)
    print(rep,flush=True)
    return rep
def out(name,records):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    torch.set_num_threads(2)
    out('history_summary.csv',[compare(Path(sys.argv[1]),tag) for tag in ('software','github')])
