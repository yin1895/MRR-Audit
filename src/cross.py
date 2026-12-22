"""Pinned public programs, precisely named adapter boundaries. See README.md.
No upstream library entry point is imported during source extraction.
"""
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Tuple, Iterator, Mapping
from dataclasses import dataclass
import logging,sys,math,ast,csv
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader
from bridge import Bridge,select,quoted
from cross_sources import check,FILES
from preflight import released
from rankcheck import Design

def extract(base,name,start,stop,fn,env=None):
    code=quoted(base/(name+'.py'),start,stop)
    ns=dict(torch=torch,np=np,math=math,DataLoader=DataLoader,tqdm=lambda x:x)
    if env:ns.update(env)
    exec(compile('from __future__ import annotations\n'+code,name+'.py','exec'),ns)
    return ns[fn]

class Families:
    def __init__(self,root):
        self.base=b=check(root)
        x=dict(tasks=NS(_get_metric_name=lambda x:x))
        self.drug=extract(b,'drug',194,218,'evaluate',x)
        self.nbf=extract(b,'nbf',60,100,'evaluate',x)
        self.ultra=extract(b,'ultra',133,141,'compute_ranking')
        self.dgl=extract(b,'dgl',487,514,'forward_test_wikikg',{
            'F':NS(sum=torch.sum,asnumpy=lambda a:a.cpu().numpy()),
            'cuda':None,'reshape':lambda x,*args:x.reshape(*args)})
        self.seq=extract(b,'tgbseq',12,30,'eval')
        self.keen=extract(b,'keer',54,104,'from_scores',{'logger':logging.getLogger(),
                              'Ranks':NS}).__get__(None,NS)
        self.pyg=extract(b,'pyg',93,136,'test')
    def rank(self,name,y,t,mask=None):
        cfg=NS(metric=['mrr','mr','hits@1'],filtered_ranking=mask is not None)
        if name=='drug':return self.drug(cfg,y,(mask,t))['mrr']
        if name=='nbf':return self.nbf(cfg,y,(mask,t,None))['mrr']
        if name=='ultra':return (1./self.ultra(y,t,mask).float()).mean()
        if name=='dgl':
            # The WikiKG validation method expects ans = index in the candidate matrix.
            logs=[]
            self.dgl(NS(predict_score_wikikg=lambda *a,**kw:y),t,t,y,'Valid',logs)
            return np.mean([l['MRR'] for l in logs])
        raise ValueError(name)

def slots(x,B,m):
    return x.reshape(B,m+1).astype('f4')

def cases(root,B,m):
    fam=Families(root)
    b=fam.base
    tgb=Bridge(root,'github')
    yield 'TGB-Seq','native','average',lambda y:float(fam.seq(None,y[:,0],y[:,1:]).mean())
    def keen(y):
        x=torch.from_numpy(y)
        return float(fam.keen(x[:,0,None],x).realistic.reciprocal().mean())
    yield 'PyKEEN','realistic','average',keen
    def pyg(y):
        class Scores:
            num_nodes=m+1
            def __call__(self,h,r,t):return torch.from_numpy(y)[h,t]
        z=torch.zeros(B,dtype=torch.long)
        return fam.pyg(Scores(),torch.arange(B),z,z,128,log=False)[1]
    yield 'PyG-KGE','sort','sort',pyg
    t=torch.zeros(B,dtype=torch.long)
    for tag in ['drug','nbf','ultra','dgl']:
        for mask in ([False,True] if tag!='dgl' else [False]):
            def one(y,tag=tag,mask=mask):
                x=torch.from_numpy(y)
                keep=torch.ones_like(x,dtype=torch.bool)
                keep[:,0]=False
                return float(fam.rank(tag,x,t,keep if mask else None))
            variant='filtered-target-only' if mask else 'unfiltered' if tag!='dgl' else 'WikiKG-Valid'
            yield tag,variant,'pessimistic',one
    # Use the public example loops or the precise indicated source slices after scoring.
    bank=extract(b,'tgbbank',32,75,'test',dict(metric='mrr',BATCH_SIZE=4,
        evaluator=tgb.evaluator))
    def bankfn(y):
        z=np.arange(y.size).reshape(y.shape)
        fake=NS(predict_link=lambda u,v:y.ravel()[v],update_memory=lambda *a:None)
        bank.__globals__['edgebank']=fake
        data=dict(sources=np.arange(len(y)),destinations=z[:,0],timestamps=np.arange(len(y)))
        neg=NS(query_batch=lambda u,*a,**kw:z[u,1:])
        return bank(data,np.ones(len(y),bool),neg,'test')
    yield 'TGB-Wiki-EdgeBank','test_loop','average',bankfn
    def tgb_tail(file,start,end,score_key):
        code=compile(quoted(b/(file+'.py'),start,end),file+'.py','exec')
        def fn(y):
            perf=[]
            for y0 in y:
                t=torch.from_numpy(y0)
                state={'np':np,'metric':'mrr','evaluator':tgb.evaluator,'perf_list':perf,
                       score_key:t[:,None] if score_key=='y_pred' else t[None,:]}
                exec(code,state)
            return np.mean(perf)
        return fn
    yield 'TGB-Wiki-TGN','lines166-171','average',tgb_tail('tgbtgn',166,171,'y_pred')
    yield 'TGB-RRGCN','lines149-155','average',tgb_tail('tgbrrg',149,155,'scores_b')
    code=compile(quoted(b/'tgbseqex.py',165,167),'tgbseqex.py','exec')
    def seq_tail(y):
        res=[]
        state=dict(positive_probabilities=y[:,0],negative_probabilities=y[:,1:].ravel(),
            num_negs=m,to_test_mask=np.ones(B,dtype=bool),
            evaluate_metrics=res,evaluator=NS(eval=lambda p,n:fam.seq(None,p,n)))
        exec(code,state)
        return np.mean(res)
    yield 'TGB-Seq-example','lines165-167','average',seq_tail
    sort=compile(quoted(b/'cog.py',102,126),'cog.py','exec')
    def cog(y):
        logs=[]
        exec(sort,dict(torch=torch,score=torch.from_numpy(y),mode='tail-batch',
            positive_sample=torch.zeros((B,3),dtype=torch.long),batch_size=B,logs=logs))
        return np.mean([l['MRR'] for l in logs])
    yield 'CogDL','lines102-126','sort',cog

def ogb(root,y,batch):
    b=check(root)
    assert y.shape[1]==1001
    run=extract(b,'ogbmlp',73,104,'test')
    evaluator=released(root,'ogb','1.3.6','torch').__closure__
    # Access a fresh copy of the pinned OGB class stored in the verified adapter.
    ev=next(s.cell_contents for s in evaluator if s.cell_contents.__class__.__name__=='Evaluator')
    z=torch.arange(y.size).view(len(y),-1)
    data=dict(source_node=torch.arange(len(y)),target_node=z[:,0],target_node_neg=z[:,1:].contiguous())
    class Echo:
        def eval(self):pass
        def __call__(self,a,b):return b
    splits=dict.fromkeys(['eval_train','valid','test'],data)
    return run(Echo(),torch.from_numpy(y).reshape(-1,1),splits,ev,batch)[2]

def probe(root):
    # Strict winner and loser have no positive/negative ties. A unique mixed rank
    # yields a control between the endpoints. No forced average ties for pessimistic APIs.
    B=11;m=20
    rr=np.random.default_rng(812).permuted(np.tile(np.arange(m+1),(B,1)),axis=1)
    wins=np.zeros_like(rr);wins[:,0]=2
    loss=-wins
    codes={'strict_win':wins,'strict_loss':loss,'different_ranks':rr,'all_equal':wins*0}
    out=[]
    def checkit(name,mode,tie,fn,key,y):
        x=y.astype('f4')
        more=(x[:,1:]>x[:,0,None]).sum(1)
        same=(x[:,1:]==x[:,0,None]).sum(1)
        p=float(np.mean(1/(1+more+(.5 if tie=='average' else 1)*same)))
        if tie=='sort' and same.any():p=None
        try:
            val=float(fn(x))
            status='record-only' if p is None else 'pass' if abs(val-p)<5e-7 else 'mismatch'
        except Exception as e:
            val=type(e).__name__+' '+str(e)[:90];status='exception'
        out.append(dict(implementation=name,variant=mode,tie=tie,probe=key,B=len(y),m=y.shape[1]-1,
                     value=val,expected=p,status=status))
    for name,mode,tie,fn in cases(root,B,m):
        for key,y in codes.items():checkit(name,mode,tie,fn,key,y)
    for batch in [4096,10]:
        y=np.zeros((B,1001),'f4');y[:,0]=1.
        checkit('OGB-Citation2-MLP','batch-'+str(batch),'average',
            lambda w:ogb(root,w,batch),'strict_win',y)
    with open('cross.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    for r in out:
        if r['probe']=='strict_win' or r['status']=='exception':print(r['implementation'],r['variant'],r['status'],r['value'])
if __name__=='__main__':
    from hashlib import sha256
    root=Path(sys.argv[1])
    for line in Path(__file__).with_name('packages.sha256').read_text().splitlines():
        h,p=line.split()
        assert sha256((root/'rankv'/p).read_bytes()).hexdigest()==h
    probe(root)
