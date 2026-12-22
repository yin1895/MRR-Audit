"""Five smoke probes suggested by the adversarial discussion, plus stronger controls.
Separate score-to-rank checks from rank-to-split aggregation checks.
"""
from pathlib import Path
import sys,csv,warnings
import numpy as np,torch
from torch.utils import data as torch_data
from preflight import released,tgb_adapters,wrap
from packages import VERSIONS
from cross import cases,ogb
from bridge import quoted
from sources import check as check_source
from cross_sources import check
from robust import check as robust_check,gen
from fb_data import data
from kg_check import filters

EPS=5e-7
def table(name,out):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)

def probes(B,m):
    wins=np.zeros((B,m+1),'f4');wins[:,0]=1
    yield 'win',wins,1.
    yield 'loss',-wins,1./(m+1)
    yield 'tie',wins*0,None
    gg=gen(B,m,EPS,seed=499)
    for _ in range(2):
        key,x,q=next(gg);yield key,x.astype('f4'),float(q)

def scalar(root):
    out=[]
    def test(key,label,kind,fn,B,m):
        ans={};bad=[]
        for k,u,z in probes(B,m):
            if k=='tie':
                if kind=='sort':
                    ans[k]='protocol';continue
                z=1/(1+m*(.5 if kind=='average' else 1.))
            try:
                w=float(fn(u))
                ans[k]=abs(w-z)
                if not abs(w-z)<=EPS:bad.append(k)
            except Exception as e:
                ans[k]=type(e).__name__;bad.append('exception')
        try:
            r=robust_check(lambda v:fn(v.reshape(B,m+1).astype('f4')),B,m,EPS,20,43271)
            first='pass' if r.passed else r.key;calls=r.calls
        except Exception as e:
            first='exception';calls=None
        rng=np.random.default_rng(1408)
        y=rng.random((B,m+1))
        reference=float((1/(1+(y[:,1:]>y[:,0,None]).sum(1))).mean())
        order=np.argsort(np.argsort(y,axis=1),axis=1).astype('f4')
        try:rand=abs(float(fn(order))-reference)
        except Exception as e:rand=type(e).__name__
        out.append(dict(implementation=key,variant=label,tie_policy=kind,B=B,m=m,
                    smoke=bad[0] if bad else 'pass',**ans,one_random=rand,
                    robust=first,calls=calls))
    B=11;m=20
    for key,label,kind,fn in cases(root,B,m):test(key,label,kind,fn,B,m)
    for package,v in VERSIONS:
        for lib in ['numpy','torch']:
            fn=wrap(released(root,package,v,lib),B,m)
            policy='sort' if package=='ogb' and v=='1.3.3' else 'average'
            test(package+'-'+v,lib,policy,fn,B,m)
    for b in [10,4096]:
        test('OGB-Citation2-MLP',str(b),'average',lambda x:ogb(root,x,b),B,1000)
    for tag,m in [('github',20),('software',1000)]:
        for label,fn in tgb_adapters(root,tag,11,m):
            test('STHN-'+tag,label,'average',fn,11,m)
    table('simple.csv',out)
    for r in out:
        if r['smoke']!='pass' or r['robust']!='pass':
            print(r['implementation'],r['variant'],r['smoke'],r['robust'])

def aggregation(root):
    rows=[]
    def run(name,variant,kind,width,weights,score,randomseed):
        n=len(width)
        rng=np.random.default_rng(randomseed)
        q=weights-1./n
        loss=width/(1+width)
        # L1 on the positive and negative parts accounts for ragged widths.
        a=np.maximum(q,0)@loss
        b=np.maximum(-q,0)@loss
        worst=max(a,b)
        seen=[]
        def check_case(key,j,rank):
            observed=score(rank)
            expected=np.mean(1./rank)
            exact=weights@(1./rank)
            delta=observed-expected
            assert abs(exact-expected)<=worst+1e-11 and abs(observed-exact)<EPS
            rows.append(dict(implementation=name,variant=variant,policy=kind,
                 queries=n,check=key,round=j,reference=expected,readout=observed,
                 absolute=abs(delta),detected=abs(delta)>EPS,math=abs(exact-expected),
                 exact_worst=worst))
            return abs(exact-expected)
        win=np.ones(n,int)
        for j,r in enumerate([win,1+width,1+width*(.5 if kind=='average' else 1),win,win]):
            check_case('smoke',j,r)
        for j in range(5):
            check_case('independent-ranks',j,rng.integers(1,width+2))
            check_case('row-cut',j,1+width*rng.integers(0,2,n))
        val=check_case('weight-witness',0,1+width*(q>0 if a>=b else q<0))
        assert abs(val-worst)<1e-11
        print(name,variant,'5smoke/5random/5cut/worst',[
              max(x['absolute'] for x in rows[-16:] if x['check']==k)
              for k in ['smoke','independent-ranks','row-cut','weight-witness']])
    # End of public STHN test loop with valid ranks passed to each batch.
    for name,m in [('software',1000),('github',20)]:
        inp=np.genfromtxt('public_edgebank_'+name+'.csv',delimiter=',',names=True)
        sizes=inp['n'].astype(int);n=sizes.sum()
        weights=np.repeat(1./(len(sizes)*sizes),sizes)
        begin=np.r_[0,np.cumsum(sizes)[:-1]]
        code=compile(quoted(check_source(root)/('examples/linkproppred/thgl-'+name+'/sthn.py'),321,321),'TGB:sthn','exec')
        def score(rank):
            # Isolate aggregation. Inputs use float64 per-batch means to remove
            # rounding noise in the rank computation.
            d={'np':np,'perf_list':list(np.add.reduceat(1./rank,begin)/sizes)}
            exec(code,d)
            return float(d['perf_metrics_mean'])
        run('THGL-STHN',name,'average',np.full(n,m,int),weights,score,997)
    # ULTRA sampling and final MRR formula as in distribution.py, filtered protocol.
    src=check(root)/'ultrarun.py'
    sampler=compile(quoted(src,127,127),'ULTRA-sampler','exec')
    code=compile(quoted(src,205,205),'ULTRA-MRR','exec')
    t,v,e,n,k=data(root)
    truths=filters(np.concatenate([t,v,e]))
    width=np.array([[n-len(set(truths[(0,h,r)])),n-len(set(truths[(1,y,r)]))] for h,y,r in e]).ravel()
    for ws in [1,2,4,8,16,32]:
        batches=[]
        for rank in range(ws):
            ctx=dict(torch_data=torch_data,test_triplets=torch.tensor(e),world_size=ws,rank=rank)
            exec(sampler,ctx)
            batches.append(np.array(list(ctx['sampler'])))
        ids=(2*np.concatenate(batches)[:,None]+np.arange(2)).ravel()
        weights=np.bincount(ids,minlength=len(width))/len(ids)
        def score(rank):
            d={'_ranking':torch.tensor(rank[ids],dtype=torch.long)}
            exec(code,d)
            return float(d['score'])
        run('ULTRA-FB',ws,'pessimistic',width,weights,score,981)
    table('simple_weights.csv',rows)

if __name__=='__main__':
    warnings.simplefilter('ignore',FutureWarning)
    warnings.simplefilter('ignore',DeprecationWarning)
    root=Path(sys.argv[1]);scalar(root);aggregation(root)
