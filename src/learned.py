"""Fixed trained ranker + two reducers. Preserve *every* score, including ties."""
from bridge import Bridge
from trace import edges,candidates,test,verify
from pathlib import Path
import numpy as np, sys, time, csv
import torch
from torch import nn
from batching import intervals,append

def build_features(root,name):
    a=edges(root,name)
    t,u,v,r=a.T
    h,l=np.searchsorted(t,np.quantile(t,[.55,.70]),side='right')
    pts=np.searchsorted(t,np.quantile(t,[.45,.65]),side='right')
    fp=root/('thgl-'+name+'_nodetype.csv')
    verify(fp)
    import polars as pl
    info=pl.read_csv(fp).to_numpy()
    N=len(info)
    assert np.array_equal(info[:,0],np.arange(N)) and a[:,1:3].max()==N-1
    types=info[:,1].astype('i4')
    np.save(root/('thgl-'+name+'-types.npy'),types)
    def snap(end,short):
        # Frozen aggregates. Fit on events after the .55 snapshot. Score the test
        # with the .70 snapshot, with no validation or test edge used in features.
        X=np.empty((N,6),'f4')
        for j,ids in enumerate([u,v]):
            count=np.bincount(ids[:end],minlength=N)
            recent=np.bincount(ids[short:end],minlength=N)
            last=np.zeros(N,'i4')
            np.maximum.at(last,ids[:end],t[:end])
            lag=np.where(count==0,int(t[end-1]-t[0])+1,t[end-1]-last)
            X[:,3*j]=np.log1p(count)
            X[:,3*j+1]=np.log1p(recent)
            X[:,3*j+2]=np.log1p(lag)/4
        return X
    x0=snap(h,pts[0])
    x1=snap(l,pts[1])
    np.save(root/(name+'-features.npy'),x1)
    available=(x1[:,0]+x1[:,3])>0
    pools=[np.flatnonzero((types==z)&available) for z in range(types.max()+1)]
    rng=np.random.default_rng(4419)
    q=np.sort(rng.choice(l-h,120000,replace=False))+h
    neg=np.empty(len(q),'i4')
    for z,pool in enumerate(pools):
        ix=np.flatnonzero(types[v[q]]==z)
        if not len(ix):continue
        assert len(pool)>1
        pos=np.searchsorted(pool,v[q[ix]])
        assert np.array_equal(pool[pos],v[q[ix]])
        jj=rng.integers(len(pool)-1,size=len(ix))
        neg[ix]=pool[jj+(jj>=pos)]
    assert not (neg==v[q]).any()
    np.savez(root/(name+'-learn.npz'),x=np.stack([x0[u[q]],x0[v[q]],x0[neg]],axis=1))
    print(name,'feature cutoffs',h,l,'training pairs',len(q),'types',len(pools))

def scorer(bridge,root,name,seed,device):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    # Use the exact public EdgePredictor_per_node with upstream STHN_Interface.
    net=bridge.ns['STHN_Interface'](None,dict(dim_in_time=0,dim_in_node=6,predict_class=1))
    net.to(device)
    model=net.edge_predictor
    data=torch.as_tensor(np.load(root/(name+'-learn.npz'))['x'],device=device)
    opt=torch.optim.Adam(net.parameters(),lr=0.002)
    for epoch in range(5):
        order=rng.permutation(len(data))
        net.train()
        for lo in range(0,len(order),1024):
            sub=data[order[lo:lo+1024]]
            x=sub.transpose(0,1).reshape(-1,6)
            opt.zero_grad(set_to_none=True)
            loss,pred,labels=net([],1,x)
            loss.backward()
            opt.step()
    net.eval()
    print(name,seed,'last training batch loss',round(float(loss.detach()),5))
    return net

@torch.no_grad()
def score_rows(net,x,src,dst,chunk=32768):
    # One source/target pair per score. Chunk the original unmodified scoring head.
    n=dst.shape[1]
    b=max(1,chunk//n)
    res=[]
    for i in range(0,len(src),b):
        a=src[i:i+b];z=dst[i:i+b]
        ids=np.concatenate([a,z.T.ravel()])
        xx=x[torch.as_tensor(ids.astype('i8'),device=x.device)]
        pos,neg=net.edge_predictor(xx,n-1)
        res.append(torch.cat([pos,neg],0).reshape(n,-1).T)
    return torch.cat(res,0).cpu().numpy()

def run(root,name,seed,device):
    tic=time.time()
    a=edges(root,name);lo=test(a);neg=candidates(root,name,a)
    u,v=a[lo:,1],a[lo:,2]
    ref=Bridge(root,name)
    net=scorer(ref,root,name,seed,device)
    x=torch.tensor(np.load(root/(name+'-features.npy')),device=device)
    correct=[];old=[];shifted=[];weights=[];out=[]
    for ix,(l,r) in enumerate(intervals(lo,len(a),600)):
        i,j=l-lo,r-lo
        src=u[i:j]
        dst=np.column_stack([v[i:j],neg[i:j]])
        scores=score_rows(net,x,src,dst)
        if ix==0:
            flat=torch.as_tensor(np.r_[src,dst.T.ravel()].astype('i8'),device=device)
            # Full-head parity check on a bounded slice of the first batch.
            ns=min(16,len(src));m=dst.shape[1]
            ids=torch.as_tensor(np.r_[src[:ns],dst[:ns].T.ravel()].astype('i8'),device=device)
            with torch.no_grad():_,direct,_=net([],m-1,x[ids])
            np.testing.assert_allclose(scores[:ns],direct.cpu().numpy().reshape(m,ns).T,atol=1e-5,rtol=1e-5)
        p=scores[:,0]; z=scores[:,1:]
        value=ref.aligned(p,z)
        # Independent count formula with average ties.
        rank=1+((z>p[:,None]).sum(1)+(z>=p[:,None]).sum(1))*.5
        assert abs((1/rank).mean()-value)<2e-7
        # Change only the last reducer in the example. Same logits, same candidates.
        stream=torch.from_numpy(scores.T.ravel()[:,None])
        source=ref.wrap(stream)[0]
        # Cyclically rotate whole queries to expose dependence on the first row.
        rot=ref.wrap(torch.from_numpy(np.roll(scores,1,axis=0).T.ravel()[:,None]))[0]
        correct.append(value);old.append(source);shifted.append(rot);weights.append(j-i)
        out.append([int(l),j-i,value,source,rot])
        if ix and ix%1000==0:print(name,seed,ix,'sec',int(time.time()-tic))
    np.savetxt('trained_'+name+'_'+str(seed)+'.csv',out,fmt=['%d','%d','%.10g','%.10g','%.10g'],
               delimiter=',',header='start,n,correct,only_bad_reducer,rotated_bad_reducer',comments='')
    ans=dict(data=name,seed=seed,queries=sum(weights),m=neg.shape[1],device=device,
             exact_mrr=np.average(correct,weights=weights),bad_reducer=np.mean(old),
             equal_batches=np.mean(correct),rotated_bad=np.mean(shifted),
             mean_abs_rotation=np.abs(np.subtract(old,shifted)).mean())
    append('learned.csv',ans);print(ans,'sec',round(time.time()-tic,1))

if __name__=='__main__':
    root=Path(sys.argv[1]);dev=sys.argv[2]
    for name in sys.argv[3:]:
        if dev=='prepare':build_features(root,name)
        else:
            for seed in (101,102,103):run(root,name,seed,dev)
