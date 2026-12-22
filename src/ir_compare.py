"""Raw, order-preserving and conventional input scales at the complete class boundary."""
from pathlib import Path
from importlib.metadata import version
from itertools import combinations
import sys
import numpy as np
import torch
from torchmetrics.retrieval import RetrievalMRR
from ir_class import evaluate
from ir_inputs import SCORERS,load_inputs
from ir_neural import NAMES
from ir_replay import Released,FIELDS,output

def recorded_scores(x,ptr,k):
    """Observe individual ranks by replacing just the final mean with a logging mean."""
    saved=[]
    def mean(values,dim=None):
        saved.append(values.detach().cpu().numpy().copy())
        return values.mean() if dim is None else values.mean(dim=dim)
    t=torch.tensor(x.copy())
    ids=torch.repeat_interleave(torch.arange(len(ptr)-1),torch.tensor(np.diff(ptr),dtype=torch.long))
    rel=torch.zeros(len(x),dtype=torch.long);rel[ptr[:-1]]=1
    m=RetrievalMRR(top_k=k or None,aggregation=mean)
    m.update(t,rel,indexes=ids)
    total=float(m.compute())
    assert len(saved)==1 and len(saved[0])==len(ptr)-1
    # The ordinary invocation must agree exactly.
    assert total==evaluate(t,ptr,k,0,True)
    return total,saved[0]

def main(cache,base):
    assert version('torchmetrics')=='1.9.0'
    torch.set_num_threads(2)
    rules=Released(load_inputs(cache,True))
    with np.load(base/'ir_stack.npz',allow_pickle=False) as f:
        ptr=f['indptr'].astype('i8');ids=f['ordinal']
        lexical=f['scores']
    all_records=[];pairs=[];reports=[];scores=[];per_query=[];inputs=[]
    for i,tag in enumerate(NAMES+SCORERS):
        if tag in SCORERS:
            x=lexical[:,i-len(NAMES)].copy()
            alt=x.copy();alt[alt==0]=2.**-60
            natural=x.copy()
        else:
            with np.load(base/f'ir_neural_{tag}.npz',allow_pickle=False) as f:
                assert np.array_equal(ptr,f['indptr'])
                x=f['raw']
            alt=np.empty_like(x)
            natural=(x+1)/2 if tag=='dual' else torch.sigmoid(torch.tensor(x.copy())).numpy()
        assert x.dtype==natural.dtype==np.float32 and 0<=natural.min()<=natural.max()<=1
        n=len(ptr)-1
        tied=diff=tdiff=0
        detail=[]
        ordinal=lambda s:np.unique(s,return_inverse=True)[1]
        for l,h in zip(ptr,ptr[1:]):
            s=x[l:h]
            v=natural[l:h]
            r=ordinal(s)
            changed=not np.array_equal(r,ordinal(v))
            any_target=not np.array_equal(np.sign(s[0]-s),np.sign(v[0]-v))
            diff+=int(changed);tdiff+=int(any_target);tied+=int(np.sum(s==s[0])>1)
            if tag in NAMES:
                alt[l:h]=(r+1)/(1+r.max())
                detail.append(rules.replay(s,ids[l:h],positive_scores=alt[l:h]))
            assert np.array_equal(r,ordinal(alt[l:h]))
        if tag in NAMES:
            reports.append(np.array(detail))
        else:
            with np.load(base/'ir_replay_stack.npz',allow_pickle=False) as f:
                reports.append(f['out'][:,SCORERS.index(tag)])
        assert alt.min()>0 and alt.max()<=1
        inputs.append(np.stack([x,alt,natural],axis=1))
        direct=[];rr=[]
        for j,k in enumerate((10,0)):
            res=reports[-1][:,j]
            rec=[recorded_scores(z,ptr,k) for z in (x,alt,natural)]
            totals=np.array([x[0] for x in rec]);vals=np.stack([x[1] for x in rec],axis=1)
            mask=x[ptr[:-1]]<=0
            assert np.array_equal(vals[:,0],np.where(mask,0.,vals[:,1]))
            for p in range(2):assert np.max(np.abs(res[:,-2+p]-vals[:,p]))<1e-7
            if not tdiff and natural.min()>0:assert np.array_equal(vals[:,1],vals[:,2])
            row=dict(model=tag,cutoff=k,queries=n,tied=tied,nonpositive=int(mask.sum()),
               masked_contributions=int(np.sum(vals[:,0]!=vals[:,1])),
               activated_reorders=diff,activated_target_reorders=tdiff,
               raw=totals[0],positive=totals[1],activated=totals[2],mask_loss=totals[1]-totals[0],
               **dict(zip(FIELDS,res.mean(0))))
            all_records.append(row)
            direct.append(totals);rr.append(vals)
            print(tag,k,'target ties',tied,'nonpos',mask.sum(),'affected',row['masked_contributions'],
                  'reorders',diff,tdiff,'metrics',*np.round(totals,6),flush=True)
        scores.append(direct);per_query.append(np.stack(rr,axis=1))
    values=np.array(scores)
    vals=np.stack(per_query,axis=1)
    rpt=np.stack(reports,axis=1)
    tags=NAMES+SCORERS
    np.savez_compressed('ir_modern.npz',names=np.array(tags),scores=np.stack(inputs,axis=1),
            totals=values,rr=vals,output=rpt,fields=np.array(FIELDS))
    for i,h in combinations(range(len(tags)),2):
        if i>=len(NAMES):continue
        for j,k in enumerate((10,0)):
            a,b,c=values[i,j]-values[h,j]
            differences=rpt[:,i,j]-rpt[:,h,j]
            binding=dict(A=tags[i],B=tags[h],cutoff=k,queries=len(ptr)-1,
                   raw=a,positive=b,activated=c,flip=a*b<0,strong=a*b<0 and min(abs(a),abs(b))>=.01,
                   natural_flip=a*c<0,natural_strong=a*c<0 and min(abs(a),abs(c))>=.01)
            pairs.append(dict(**binding,**dict(zip(FIELDS,differences.mean(0)))))
            if k and a*b<0:print('flip',tags[i],tags[h],*np.round([a,b,c],6),flush=True)
    output('ir_modern',all_records)
    output('ir_modern_pairs',pairs)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
