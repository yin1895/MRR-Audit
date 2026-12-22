"""One-query diagnostic for the previously identified source-history changes.

This is a controlled replay on selected rows, not a full-batch estimate.
Start anew with identical weights, role assignments and shape in each arm.
"""
from pathlib import Path
import argparse
import contextlib
import tempfile
import hashlib
import time
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from native_path import context, setup, network, sample, edges, candidates, test_start, TAG, HERE
from refit_eval import parameters
from native_fit import digest, SEEDS
from native_summary import read

BATCH = 32
ARMS = ('full','source','through')
OBS = ('higher','tied','changed_logits','crossed','crossed_1e5','target','largest','stable_changed')
META = ('query','source_full','source_cut','dest_changed','scale_changed','unscaled',
        'scale_outside','checked','source_added','dest_added','n_edges')


def groups(events, negatives, idx):
    t=events[idx,0].astype('i8')
    roots=np.column_stack((events[idx,1:3],negatives[idx])).astype('i8')
    assert roots.shape==(len(idx),1002)
    return roots,t


def record_index(g):
    ptr=g['indptr'].astype('i8')
    ofs=np.repeat(np.arange(len(ptr)-1,dtype='i8')*(2**32),np.diff(ptr))
    plain=ofs+g['ts'].astype('i8')
    rounded=ofs+g['ts'].astype('f4').astype('i8')
    assert (np.diff(plain)>=0).all() and (np.diff(rounded)>=0).all()
    return ptr,plain,rounded


def earlier(g,index,ns,roots,t):
    # Independent array construction on every slot for the time-cut variant.
    ptr,plain,rounded=index
    k=roots*(2**32)
    left=ptr[roots]
    right=plain.searchsorted(k+t[:,None],side='right')
    end=rounded.searchsorted(k+t[:,None].astype('f4').astype('i8'),side='left')
    assert ((left<=end)&(end<=right)&(right<=ptr[roots+1])).all()
    n=np.minimum(51,right-left).ravel()
    edges=np.r_[0,n.cumsum()]
    row=np.repeat(np.arange(len(n),dtype='i4'),n)
    pos=(right.ravel()-n)[row]+np.arange(len(row))-edges[row]
    short=dict(indptr=edges.astype('i4'),indices=row,eid=g['eid'][pos],ts=g['ts'][pos])
    agent=ns['get_parallel_sampler'](short,50)[0]
    agent.reset()
    agent.sample(np.arange(len(n)).tolist(),np.repeat(t.astype('f4'),1002).tolist())
    ans=agent.get_ret()[0]
    size=(end-np.maximum(left+1,right-50)).clip(min=0).ravel()
    who=np.repeat(np.arange(len(size),dtype='i4'),size)
    sub=end.ravel()[who]-1-(np.arange(len(who))-(size.cumsum()-size)[who])
    assert np.array_equal(ans.row(),who) and np.array_equal(ans.eid(),g['eid'][sub])
    spans=np.r_[0,size.reshape(len(t),1002).sum(1).cumsum()]
    return [(who[a:b]-j*1002,g['eid'][sub[a:b]]) for j,(a,b) in enumerate(zip(spans,spans[1:]))]


def counts(row):
    return np.bincount(row,minlength=1002).astype('i4')


def sorted_ids(events,row,eid,time):
    a=events[eid]
    dt=np.float32(time)-a[:,0].astype('f4')
    assert (dt>0).all()
    order=np.lexsort((-eid.astype('i8'),-a[:,2].astype('i8'),-a[:,0].astype('f4'),row))
    return row[order].astype('i8'),eid[order].astype('i8'),dt[order]


def make_inputs(ns,rr,eid,dt,scaler=None):
    ix=counts(rr)
    starts=ix.cumsum()-ix
    index=rr*50+np.arange(len(rr))-starts[rr]
    assert np.all(ix<=50)
    q=torch.from_numpy(dt).float().reshape(-1,1)
    if len(q):
        if scaler is None:
            scaler=MinMaxScaler().fit(q)
        scaled=scaler.transform(q).ravel().astype('f4')*1000
    else:
        scaled=np.empty(0,'f4')
    x=[ns['edge_feats'][eid],torch.from_numpy(scaled),1002,torch.from_numpy(index)]
    return x, scaler


def prep(ns,events,when,orig,cut):
    a,b=orig
    u,v=cut
    n,m=counts(a),counts(u)
    assert m[0]>n[0] and np.all(m>=n)
    # Cutting the future only extends the inspected time interval into the past.
    mask=np.arange(len(u))-(m.cumsum()-m)[u] < n[u]
    assert np.array_equal(a,u[mask]) and np.array_equal(b,v[mask])
    z=sorted_ids(events,a,b,when)
    post=sorted_ids(events,u,v,when)
    one=sorted_ids(events,np.r_[u[:m[0]],a[n[0]:]],np.r_[v[:m[0]],b[n[0]:]],when)
    x,scaler=make_inputs(ns,*z)
    y,own=make_inputs(ns,*post)
    # If no original scale exists, there was no other input that could change.
    partial,_=make_inputs(ns,*one,scaler=scaler if scaler is not None else own)
    assert torch.equal(x[0][n[0]:],partial[0][m[0]:])
    assert torch.equal(x[1][n[0]:],partial[1][m[0]:])
    assert torch.equal(x[3][n[0]:],partial[3][m[0]:])
    changed=int(scaler is None or np.any(scaler.scale_!=own.scale_) or
                 np.any(scaler.min_!=own.min_))
    outside=int(((partial[1]<0)|(partial[1]>1000)).sum())
    return (x,partial,y),dict(source_full=n[0],source_cut=m[0],
             dest_changed=np.count_nonzero(n[1:]!=m[1:]),scale_changed=changed,
             unscaled=int(scaler is None),scale_outside=outside,checked=0,
             source_added=m[0]-n[0],dest_added=(m[1:]-n[1:]).sum(),n_edges=len(a))


def score(ns,net,x):
    _,p,_=net(x,1000,None)
    v=p.detach().numpy().ravel().copy()
    assert len(v)==1001 and np.isfinite(v).all()
    rank=2/(2+(v[1:]>v[0]).sum()+(v[1:]>=v[0]).sum())
    response=ns['evaluator'].eval(dict(y_pred_pos=v[:1],y_pred_neg=v[None,1:],eval_metric=['mrr']))
    assert abs(float(response['mrr'])-rank)<1e-7
    return v


def describe(ref,y):
    a=ref[1:].astype('f8')-float(ref[0])
    b=y[1:].astype('f8')-float(y[0])
    delta=np.abs(ref.astype('f8')-y)
    flipped=a*b < 0
    substantial=(np.abs(a)>1.e-5)&(np.abs(b)>1.e-5)
    return np.array([(b>0).sum(),(b==0).sum(),np.count_nonzero(delta),
                     flipped.sum(),(flipped&substantial).sum(),y[0],delta.max(),
                     (delta>1.e-5).sum()],dtype='f8')


def matched(x,y):
    return x[2]==y[2] and all(torch.equal(x[i],y[i]) for i in (0,1,3))


def build(a,cache,folder,fits):
    torch.set_num_threads(a.threads)
    events=edges(cache,TAG)
    lo=test_start(events)
    neg=candidates(cache,TAG,events)
    with np.load(fits/'prefix_lengths.npz',allow_pickle=False) as f:
        sizes=f['test']
    targets=np.flatnonzero(sizes[:,0]!=sizes[:,1])
    assert len(targets)==4908
    checks=set(targets[np.linspace(0,len(targets)-1,7,dtype=int)].tolist())
    ns,src=context(cache)
    graph=setup(cache,ns,src,events)
    index=record_index(graph)
    agent=ns['get_parallel_sampler'](graph,50)[0]
    agent.reset()
    ns['weight_reader']=lambda name,k:parameters(fits,k)
    models=[network(ns,k) for k in SEEDS]
    ids=[digest(m) for m in models]
    for k,h in zip(SEEDS,ids):
        best,=[r for r in read(fits/f'refit_{k}.csv') if r['mode']=='valid' and int(r['selected'])]
        assert h==best['digest']
    start=time.monotonic()
    for blk in range(0,len(targets),BATCH):
        if a.fixture and blk>0:
            break
        out=folder/f'block_{blk:04d}.npz'
        rows=targets[blk:blk+BATCH]
        if out.exists():
            with np.load(out,allow_pickle=False) as f:
                assert np.array_equal(f['meta'][:,0],rows) and list(f['fits'])==ids
            continue
        nodes,t=groups(events[lo:],neg,rows)
        cut=earlier(graph,index,ns,nodes,t)
        data=[];meta=[];dig=hashlib.sha256()
        for j,item in enumerate(rows):
            time0=t[j]
            torch.set_num_threads(a.threads)
            agent.sample(nodes[j].tolist(),[float(np.float32(time0))]*1002)
            ans=agent.get_ret()[0]
            original=ans.row().copy(),ans.eid().copy()
            x,summary=prep(ns,events,time0,original,cut[j])
            assert (summary['source_full'],summary['source_cut'])==tuple(sizes[item,:2])
            if item in checks:
                raw,s,_=sample(ns,events[lo+item:lo+item+1],neg[item:item+1],lo+item,True)
                torch.set_num_threads(a.threads)
                assert matched(x[0],raw) and np.array_equal(s,counts(original[0]))
                summary['checked']=1
                print('direct',item,summary,flush=True)
            meta.append([dict(query=item,**summary)[k] for k in META])
            z=[]
            for net in models:
                y=[score(ns,net,r) for r in x]
                if item in checks:
                    assert np.array_equal(y[0],score(ns,net,raw))
                if matched(x[1],x[2]):
                    assert np.array_equal(y[1],y[2])
                dig.update(np.asarray(y).tobytes())
                z.append([describe(y[0],k) for k in y])
            data.append(z)
        tmp=out.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,obs=np.asarray(data),meta=np.asarray(meta,dtype='i8'),
             fits=np.asarray(ids),digest=np.asarray(dig.hexdigest()))
        tmp.replace(out)
        print('scored',blk+len(rows),len(targets),'elapsed',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--shards',type=Path,required=True)
    p.add_argument('--fits',type=Path,default=HERE)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--fixture',action='store_true')
    args=p.parse_args()
    cache,shards,fits=map(Path.resolve,(args.cache,args.shards,args.fits))
    if args.fixture:
        shards=shards/'fixture'
    shards.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=cache) as work, contextlib.chdir(work):
        build(args,cache,shards,fits)
