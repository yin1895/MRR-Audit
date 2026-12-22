"""Whole FB15k-237 test set, both prediction directions and every entity.
The model is a small DistMult trained here. All reducers see identical logits.
"""
import sys,time,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fb_data import data
from cross import Families

class DM(nn.Module):
    def __init__(self,n,k,d):
        super().__init__()
        self.e=nn.Embedding(n,d)
        self.r=nn.Embedding(k,d)
        nn.init.normal_(self.e.weight,std=.15)
        nn.init.normal_(self.r.weight,std=.15)
    def forward(self,q):
        u,v,r=q.T
        # Tail prediction then head prediction.
        x=self.e(torch.stack((u,v),dim=1))*self.r(r)[:,None,:]
        return x@self.e.weight.T
def fit(model,t,epochs,device):
    tic=time.perf_counter()
    train=torch.as_tensor(t,device=device)
    opt=torch.optim.Adagrad(model.parameters(),lr=.08)
    for i in range(epochs):
        batch=torch.randperm(len(train),device=device)
        loss=0
        for ids in batch.split(512):
            q=train[ids]
            opt.zero_grad(set_to_none=True)
            z=model(q)
            err=F.cross_entropy(z.flatten(0,1),q[:,[1,0]].flatten())
            err.backward();opt.step()
            loss+=err.detach()*len(q)
        print(i+1,float(loss)/len(t),round(time.perf_counter()-tic,1),flush=True)
        assert torch.isfinite(loss)

def filters(rows):
    truths=defaultdict(list)
    for u,v,r in rows:
        truths[(0,u,r)].append(int(v))
        truths[(1,v,r)].append(int(u))
    return truths

def make_filter(q,truths,n,device):
    mask=np.ones((len(q),2,n),bool)
    for i,(u,v,r) in enumerate(q):
        mask[i,0,truths[(0,u,r)]]=False
        mask[i,1,truths[(1,v,r)]]=False
    return torch.as_tensor(mask,device=device)
def freq(train,n,k,device):
    fixed=np.zeros((k,2,n),'i4')
    np.add.at(fixed[:,0],(train[:,2],train[:,1]),1)
    np.add.at(fixed[:,1],(train[:,2],train[:,0]),1)
    freq=torch.as_tensor(fixed,device=device,dtype=torch.float32)
    return lambda q:freq[q[:,2]]

@torch.inference_mode()
def evaluate(maker,data_,fam,tag,seed,device):
    t,v,e,n,k=data_
    truths=filters(np.concatenate((t,v,e)))
    res=[]
    start=time.perf_counter()
    for i in range(0,len(e),192):
        rows=e[i:i+192];q=torch.as_tensor(rows,device=device)
        y=maker(q)
        target=q[:,[1,0]]
        true=y.gather(-1,target.unsqueeze(-1))
        gt=y>true;ge=y>=true
        tie=(ge.sum(-1)-gt.sum(-1))-1
        assert torch.isfinite(y).all() and (tie>=0).all()
        raw=ge.sum(-1)
        rawmask=torch.ones_like(y,dtype=torch.bool)
        rawmask.scatter_(-1,target.unsqueeze(-1),False)
        keep=make_filter(rows,truths,n,device)
        assert not keep.gather(-1,target.unsqueeze(-1)).any()
        filtered=1+(ge & keep).sum(-1)
        assert (raw==1+(ge & rawmask).sum(-1)).all()
        # Validate every direction and every example against the source rank tensor.
        assert torch.equal(fam.ultra(y,target,None),raw+1)
        assert torch.equal(fam.ultra(y,target,keep),filtered)
        assert torch.equal(fam.ultra(y,target,rawmask),raw)
        for name in ['drug','nbf','ultra']:
            for mask,rank in [(None,raw+1),(keep,filtered),(rawmask,raw)]:
                native=fam.rank(name,y,target,mask)
                answer=rank.double().reciprocal().mean()
                assert abs(float(native-answer))<5e-7
        # A tie-free subpopulation makes the issue independent of the tie convention.
        res.append(torch.stack((raw,filtered,tie),dim=-1).cpu().numpy())
    ranks=np.concatenate(res)
    np.savez_compressed('kg_'+tag+'_'+str(seed)+'.npz',ranks=ranks)
    out=[]
    for direction,x in [('tail',ranks[:,0]),('head',ranks[:,1]),('both',ranks.reshape(-1,3))]:
        for subgroup,z in [('all',x),('unique_score',x[x[:,2]==0])]:
            if not len(z):continue
            raw,filt,tie=z.T
            out.append(dict(model=tag,seed=seed,direction=direction,subgroup=subgroup,n=len(z),
                tied=int((tie>0).sum()),unfiltered_public=(1/(raw+1)).mean(),raw_correct=(1/raw).mean(),
                filtered_public=(1/filt).mean(),raw_rank_one=int((raw==1).sum()),
                public_rank_one=int((raw+1==1).sum()),avg_raw_gap=(1/raw-1/(raw+1)).mean()))
    print(tag,seed,round(time.perf_counter()-start,1),out[-2:],flush=True)
    return out

def main(root,device,epochs,seeds):
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.12)
        torch.backends.cuda.matmul.allow_tf32=False
    parts=data(root)
    t,v,e,n,k=parts
    fam=Families(root)
    rows=evaluate(freq(t,n,k,device),parts,fam,'relation_frequency',0,device)
    for seed in seeds:
        torch.manual_seed(seed)
        model=DM(n,k,128).to(device)
        ck=root/f'distmult-fb237-{seed}-{epochs}.pt'
        if not ck.exists():
            fit(model,t,epochs,device)
            torch.save(model.state_dict(),ck)
        else:
            model.load_state_dict(torch.load(ck,map_location=device,weights_only=True))
        model.eval()
        rows+=evaluate(model,parts,fam,'distmult',seed,device)
    with open('kg.csv','w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)

if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),list(map(int,sys.argv[4:])))
