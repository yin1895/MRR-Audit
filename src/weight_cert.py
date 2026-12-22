"""G-1 scalar calls suffice for unknown group masses with known within-group weights.
The experiment isolates split aggregation. It does not test the correctness of logits.
"""
from pathlib import Path
from itertools import combinations
from dataclasses import dataclass
import csv,sys
import numpy as np
from bridge import quoted,Bridge
from sources import check as tgb
from cross_sources import check as public
from fb_data import data
from kg_check import filters
from smoke import table
import torch
from torch.utils import data as torch_data

@dataclass
class Interval:
    calls:int
    estimate:list
    lower:float
    upper:float
    gap_upper:float

def certify(target,loss,ask,eps):
    # target and loss are class masses and average all-lose losses.
    # ask(i) exposes a single mean after all queries in class i lose.
    target=np.asarray(target,dtype=float)
    loss=np.asarray(loss,dtype=float)
    assert len(loss)==len(target) and np.all((loss>0)&(loss<=1))
    assert (target>0).all() and abs(target.sum()-1)<1e-12 and eps>=0
    last=int(loss.argmin())
    c=np.zeros_like(target)
    slack=0.
    for j in range(len(c)):
        if j==last:continue
        y=float(ask(j))
        assert -eps<=y<=1+eps
        c[j]=(1-y)/loss[j]
        slack+=eps*(1+loss[last]/loss[j])
    c[last]=1-c.sum()
    z=(c-target)*loss
    p=np.maximum(z,0).sum();q=np.maximum(-z,0).sum()
    # Total signed contribution of a single source of uncertainty is split
    # between class j and the balancing class. The L1 bound is conservative.
    return Interval(len(c)-1,c.tolist(),max(0.,max(p,q)-slack),min(1.,max(p,q)+slack),
                    min(2.,p+q+slack))

def experiment(root):
    import pandas as pd
    from statistics_blocks import read
    rec=[];pairs=[]
    def report(name,variant,target,loss,observed,truth,values):
        # Reconstruct from calls before reading the actual class mass vector.
        eps=5e-7
        z=certify(target,loss,observed,eps)
        ideal=certify(target,loss,lambda j:1-truth[j]*loss[j],0.)
        np.testing.assert_allclose(ideal.estimate,truth,atol=2e-15,rtol=0.)
        dif=(np.array(truth)-np.array(target))*loss
        p=np.maximum(dif,0).sum();q=np.maximum(-dif,0).sum()
        assert z.lower-1e-13<=max(p,q)<=z.upper+1e-13 and p+q<=z.gap_upper+1e-13
        assert abs(ideal.upper-max(p,q))<1e-12 and abs(ideal.gap_upper-p-q)<1e-12
        # Independent check against the explicit extremal rank vectors.
        wit=pd.read_csv('simple_weights.csv',dtype={'variant':str})
        wit=wit[(wit.implementation==name)&(wit.variant==str(variant))&(wit['check']=='weight-witness')]
        assert len(wit)==1 and abs(wit.math.iloc[0]-max(p,q))<2e-12
        start=len(pairs)
        for a,b in combinations(values,2):
            x,y=np.subtract(values[a],values[b])
            assert abs(x-y)<=p+q+1e-12
            safe=abs(x)>z.gap_upper+2*eps
            if safe:assert x*y>0
            pairs.append(dict(source=name,variant=variant,left=a,right=b,observed_gap=x,correct_gap=y,
                abs_gap_error=abs(x-y),flip=x*y<0,exact_certified=abs(x)>p+q+1e-12,
                certified=safe,undecided=not safe))
        here=pairs[start:]
        row=dict(source=name,variant=variant,groups=len(target),calls=z.calls,eps=eps,
                 max_mass_error=max(abs(np.asarray(z.estimate)-truth)),
                 true_worst=max(p,q),true_gap=p+q,lower=z.lower,upper=z.upper,gap_bound=z.gap_upper,
                 detects=z.lower>0,pairs=len(here),certified=sum(x['certified'] for x in here),
                 exact_certified=sum(x['exact_certified'] for x in here),flips=sum(x['flip'] for x in here),
                 max_measured_change=max(x['abs_gap_error'] for x in here))
        rec.append(row);print(name,variant,row,flush=True)
    for name,m in [('software',1000),('github',20)]:
        curves,n,_,_=read(name)
        names=['popularity_frozen','seen_edge_frozen','edge_frequency_frozen',
           'popularity_online','recency_online']+['head'+str(u) for u in [101,102,103]]+['STHN'+str(u) for u in [123,124,125]]
        x=pd.read_csv('public_edgebank_'+name+'.csv')
        assert np.array_equal(x.n,n)
        scores={k:curves[k][:,0] for k in names}
        scores['EdgeBank']=x.mrr.to_numpy()
        groups,ids,cnt=np.unique(n,return_inverse=True,return_counts=True)
        assert len(groups)==3
        target=groups*cnt/n.sum()
        loss=np.full(3,m/(m+1))
        agg=compile(quoted(tgb(root)/('examples/linkproppred/thgl-'+name+'/sthn.py'),321,321),'STHN-321','exec')
        def reduce(a):
            d=dict(np=np,perf_list=list(a));exec(agg,d);return float(d['perf_metrics_mean'])
        br=Bridge(root,name)
        def probe(j):
            # Use the aligned evaluator for each distinct shape, then execute
            # the public equal-batch operation on the original sequence.
            val=np.array([br.aligned(np.full(k,-1 if i==j else 1,'f4'),np.zeros((k,m),'f4'))
                          for i,k in enumerate(groups)])
            return reduce(val[ids])
        values={tag:[reduce(q),np.average(q,weights=n)] for tag,q in scores.items()}
        report('THGL-STHN',name,target,loss,probe,cnt/len(n),values)
    src=public(root)/'ultrarun.py'
    step=compile(quoted(src,127,127),'ULTRA-127','exec')
    score=compile(quoted(src,205,205),'ULTRA-205','exec')
    t,v,e,n,k=data(root)
    truths=filters(np.concatenate([t,v,e]))
    width=np.array([[n-len(set(truths[(0,h,r)])),n-len(set(truths[(1,y,r)]))] for h,y,r in e])
    prof={s:np.load('kg_distmult_'+str(s)+'.npz')['ranks'][:,:,1] for s in (51,52,53)}
    for ws in (1,2,4,8,16,32):
        all_j=[]
        for rank in range(ws):
            d=dict(torch_data=torch_data,test_triplets=torch.tensor(e),world_size=ws,rank=rank)
            exec(step,d)
            all_j.append(np.array(list(d['sampler'])))
        j=np.concatenate(all_j)
        freq=np.bincount(j,minlength=len(e))
        mult,ids,cnt=np.unique(freq,return_inverse=True,return_counts=True)
        target=cnt/len(e)
        loss=np.array([(width[ids==i]/(1+width[ids==i])).mean() for i in range(len(mult))])
        def probe(i):
            ranks=1+width*(ids==i)[:,None]
            d={'_ranking':torch.tensor(ranks[j].ravel(),dtype=torch.long)}
            exec(score,d)
            return float(d['score'])
        values={s:[np.mean(1./v[j]),np.mean(1./v)] for s,v in prof.items()}
        report('ULTRA-FB',ws,target,loss,probe,cnt*mult/len(j),values)
    table('weight_cert.csv',rec);table('weight_pairs.csv',pairs)

if __name__=='__main__':experiment(Path(sys.argv[1]))
