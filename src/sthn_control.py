"""Train the public STHN modules with a controlled, strictly historical input adapter.
This is an isolation experiment for the reducer, not a reproduction of published scores."""
import sys,time,csv,copy
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn,Tensor
from bridge import Bridge,select
from sources import check
from trace import edges,test,candidates
from batching import intervals,append

def model(root,device):
    ns=dict(nn=nn,torch=torch,Tensor=Tensor,Optional=Optional,np=np,F=F)
    choices=['get_emb','PositionalEncoding1D','Summer','TimeEncode','FeedForward',
             'TransformerBlock','_MultiheadAttention','_ScaledDotProductAttention',
             'FeatEncode','Patch_Encoding','EdgePredictor_per_node','STHN_Interface']
    select(check(root)/'modules/sthn.py',choices,ns)
    config=dict(per_graph_size=50,time_channels=100,input_channels=14,hidden_channels=100,
                out_channels=100,num_layers=1,dropout=.1,channel_expansion_factor=2,
                window_size=5,use_single_layer=False)
    head=dict(dim_in_time=100,dim_in_node=0,predict_class=1)
    return ns['STHN_Interface'](config,head).to(device)

class Histories:
    def __init__(self,a,end,device,skip):
        self.device=device;self.skip=skip
        t,u,v,r=a.T
        self.zero=int(t.min());self.span=int(t.max())-self.zero+1
        self.scale=1000./(int(t[end-1])-self.zero)
        order=np.argsort(u,kind='stable')
        self.indptr=torch.as_tensor(np.r_[0,np.bincount(u,minlength=int(a[:,1:3].max())+1).cumsum()],device=device)
        self.t=torch.as_tensor(t[order].astype('i8'),device=device)
        self.kind=torch.as_tensor(r[order].astype('i8'),device=device)
        self.keys=torch.as_tensor(u[order].astype('i8'),device=device)*self.span+self.t-self.zero
        self.eye=torch.eye(14,device=device)
        self.offsets=torch.arange(1,51,device=device)
    def end(self,nodes,times):
        key=nodes*self.span+times-self.zero
        end=torch.searchsorted(self.keys,key)
        size=(end-self.indptr[nodes]-self.skip).clamp(min=0,max=50)
        return end,size
    def inputs(self,times,end,size):
        ix=(self.offsets[None,:]<=size[:,None]).flatten().nonzero().flatten()
        row=ix//50
        events=end[row]-(ix%50+1)
        dt=times[row]-self.t[events]
        return [self.eye[self.kind[events]],dt.float()*self.scale,len(size),ix]
    def check(self,a,seed=2):
        rng=np.random.default_rng(seed)
        rows=rng.choice(len(a),128)
        z=a[rows,1].astype('i8');t=a[rows,0].astype('i8')
        n=torch.as_tensor(z,device=self.device)
        q=torch.as_tensor(t,device=self.device)
        ends,size=self.end(n,q)
        feats,dt,_,idx=self.inputs(q,ends,size)
        assert (dt>0).all()
        cols=feats.argmax(1).cpu().numpy();idx=idx.cpu().numpy();dt=dt.cpu().numpy()
        for j,(v,now) in enumerate(zip(z,t)):
            ix=np.flatnonzero((a[:,1]==v)&(a[:,0]<now))[self.skip:][-50:][::-1]
            assert np.array_equal(a[ix,3],cols[idx//50==j])
            np.testing.assert_allclose((now-a[ix,0])*self.scale,dt[idx//50==j],rtol=2e-6)
    def train_batch(self,u,v,neg,t):
        e,h=self.end(torch.cat([u,v,neg]),t.repeat(3))
        return self.inputs(t.repeat(3),e,h)
    @torch.no_grad()
    def encode(self,net,z,q,empty):
        e,h=self.end(z,q)
        ids=(h>0).nonzero().ravel()
        out=empty.expand(len(z),-1).clone()
        for sub in ids.split(4096):
            if len(sub):
                out[sub]=net.base_model(*self.inputs(q[sub],e[sub],h[sub]))
        return out,h

def train(net,g,a,end,epochs,seed,root,name):
    where=g.device
    rng=np.random.default_rng(seed+93)
    tp=np.load(root/('thgl-'+name+'-types.npy'))
    pool=[np.flatnonzero(tp==z) for z in range(tp.max()+1)]
    # One fixed transductive same-type negative per training event, exclude its target.
    src,dst=a[:end,1],a[:end,2]
    neg=np.empty(end,'i4')
    for z,ids in enumerate(pool):
        ix=np.flatnonzero(tp[dst]==z)
        if len(ix)==0:continue
        j=rng.integers(len(ids)-1,size=len(ix))
        neg[ix]=ids[j+(j>=np.searchsorted(ids,dst[ix]))]
    assert (neg!=dst).all()
    data=torch.tensor(np.column_stack([src,dst,neg,a[:end,0]]),device=where,dtype=torch.long)
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    start=time.time()
    for epoch in range(epochs):
        net.train();acc=0.
        for ix,sub in enumerate(data.split(600)):
            inp=g.train_batch(*sub.T)
            opt.zero_grad(set_to_none=True)
            loss,_,_=net(inp,1,None)
            loss.backward();opt.step()
            acc+=loss.detach()*len(sub)
            if ix in (5,100,500,1000,1500):print('training batch',epoch+1,ix,round(time.time()-start,1))
        print('training',epoch+1,len(data),float(acc)/len(data),round(time.time()-start,1),flush=True)
        assert torch.isfinite(acc)
    net.eval()

@torch.no_grad()
def evalbatch(net,g,x,neg,empty,head):
    m=neg.shape[1];b=len(x)
    logits=[];present=[];raw_diff=0.
    for l in range(0,b,48):
        q=x[l:l+48];n=neg[l:l+48]
        z=torch.tensor(np.column_stack([q[:,1:3],n]).ravel(),device=g.device,dtype=torch.long)
        t=torch.tensor(q[:,0].repeat(m+2),device=g.device,dtype=torch.long)
        emb,h=g.encode(net,z,t,empty)
        emb=emb.view(len(q),m+2,-1)
        packed=emb.transpose(0,1).reshape(-1,emb.shape[-1])
        # Use the same public prediction head with higher precision for its final
        # affine computations so identical input rows do not spuriously break ties.
        pos,bad=head(packed.double(),m)
        scores=torch.cat([pos,bad]).float().reshape(m+1,len(q)).T
        if l==0:
            p0,n0=net.edge_predictor(packed,m)
            other=torch.cat([p0,n0]).reshape(m+1,len(q)).T
            raw_diff=float((other-scores).abs().max())
            assert raw_diff<2e-4
        logits.append(scores);present.append(h.view(len(q),m+2)[:,1:])
    y=torch.cat(logits).cpu().numpy()
    count=torch.cat(present).cpu().numpy()
    ties=(count[:,0,None]==0)&(count[:,1:]==0)
    assert ((y[:,1:]==y[:,0,None])|(~ties)).all()
    return y,ties.sum(1),raw_diff

@torch.no_grad()
def evaluate(root,net,g,a,name,seed,epochs,limit=0):
    lo=test(a);neg=candidates(root,name,a)
    bridge=Bridge(root,name)
    net.eval();head=copy.deepcopy(net.edge_predictor).double()
    start=time.time();out=[]
    empty=net.base_model(g.eye[:0],g.eye.new_empty((0,)),1,g.offsets[:0])
    blocks=list(intervals(lo,len(a),600))
    if limit:
        use=np.sort(np.random.default_rng(971).choice(len(blocks),limit,replace=False))
        blocks=[blocks[i] for i in use]
    m=neg.shape[1]
    for count,(l,r) in enumerate(blocks):
        y,ties,drift=evalbatch(net,g,a[l:r],neg[l-lo:r-lo],empty,head)
        z=bridge.aligned(y[:,0],y[:,1:])
        rraw=1./(1+(y[:,1:]>y[:,0,None]).sum(1)+.5*(y[:,1:]==y[:,0,None]).sum(1))
        assert (rraw<=2/(ties+2)+1e-14).all() and abs(z-rraw.mean())<2e-7
        leg=bridge.wrap(torch.from_numpy(y.T.ravel()[:,None]))[0]
        out.append([l,r-l,z,leg,float(np.mean(2/(ties+2))),int((ties>0).sum()),drift])
        if count in (0,2,10) or count%50==49:
            print('test block',count+1,len(blocks),z,leg,round(time.time()-start,1),flush=True)
    table=np.array(out)
    def avg(j):return np.average(table[:,j],weights=table[:,1])
    result=dict(name=name,seed=seed,epochs=epochs,skip=g.skip,n=int(table[:,1].sum()),width=m,
        correct=avg(2),example_reducer=table[:,3].mean(),example_weighted=avg(3),
        cap=avg(4),empty_tied=int(table[:,5].sum()),max_sampled_head_diff=table[:,6].max())
    print(result,flush=True)
    np.savetxt(f'sthn_{name}_{seed}_{epochs}_{g.skip}_{limit}.csv',table,
        header='start,n,mrr,example_reducer,cap,forced_ties,head_max_diff_first_chunk',
        fmt=['%d','%d','%.10g','%.10g','%.10g','%d','%.10g'],delimiter=',',comments='')
    append('sthn.csv',result)

def run(root,name,seed,device,skip,epochs,limit):
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.28)
        torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(seed)
    a=edges(root,name);end=int(np.searchsorted(a[:,0],np.quantile(a[:,0],.70),side='right'))
    net=model(root,device)
    print('public STHN train params',sum(p.numel() for p in net.parameters() if p.requires_grad))
    g=Histories(a,end,device,skip)
    g.check(a)
    ck=root/f'public-sthn-{name}-{seed}-{epochs}-{skip}.pt'
    if not ck.exists():
        train(net,g,a,end,epochs,seed,root,name);torch.save(net.state_dict(),ck)
    else:net.load_state_dict(torch.load(ck,map_location=device,weights_only=True))
    evaluate(root,net,g,a,name,seed,epochs,limit)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],*map(int,sys.argv[5:]))
