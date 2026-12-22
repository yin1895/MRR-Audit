"""Raw float32 public prediction head on the primary controlled histories.
Count how often the numerics actually preserve mathematical ties. Keep all runs.
"""
from pathlib import Path
import csv,sys,time
import torch
import numpy as np
from bridge import Bridge
from sthn_control import Histories,model
from batching import intervals
from trace import edges,candidates,test

@torch.no_grad()
def run(root,name,seed,device='cuda'):
    torch.set_num_threads(2)
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.32)
    a=edges(root,name);lo=test(a);neg=candidates(root,name,a)
    end=int(np.searchsorted(a[:,0],np.quantile(a[:,0],.70),side='right'))
    net=model(root,device)
    net.load_state_dict(torch.load(root/f'public-sthn-{name}-{seed}-2-0.pt',weights_only=True,map_location=device))
    net.eval()
    g=Histories(a,end,device,0)
    empty=net.base_model(g.eye[:0],g.eye.new_empty((0,)),1,g.offsets[:0])
    br=Bridge(root,name)
    tic=time.perf_counter()
    m=neg.shape[1]
    rows=[]
    for num,(l,h) in enumerate(intervals(lo,len(a),600)):
        ys=[];known=[]
        for i in range(l,h,48):
            j=min(h,i+48);q=a[i:j];k=neg[i-lo:j-lo]
            z=torch.tensor(np.column_stack([q[:,1:3],k]).ravel(),device=device,dtype=torch.long)
            t=torch.tensor(q[:,0].repeat(m+2),device=device,dtype=torch.long)
            emb,n=g.encode(net,z,t,empty)
            b=emb.view(len(q),m+2,-1).transpose(0,1).reshape(-1,emb.shape[-1])
            p,nn=net.edge_predictor(b,m)
            ys.append(torch.cat([p,nn]).view(m+1,len(q)).T)
            known.append(n.view(len(q),m+2)[:,1:]==0)
        y=torch.cat(ys).cpu().numpy();e=torch.cat(known).cpu().numpy()
        assert y.dtype==np.float32 and np.isfinite(y).all()
        pairs=e[:,:1]&e[:,1:]
        x=y[:,1:];p=y[:,:1]
        win=(x>p);tie=(x==p)
        loss=(x<p)
        gt=(pairs&win);lt=(pairs&loss)
        d=2*win.sum(1)+tie.sum(1)
        adjusted=d-gt.sum(1)+lt.sum(1)
        ref=np.mean(2./(d+2));same=np.mean(2./(adjusted+2))
        cap=np.mean(2./(2+pairs.sum(1)))
        assert same<=cap+1e-14
        correct=br.aligned(y[:,0],x)
        assert abs(correct-ref)<2e-7
        example=br.wrap(torch.from_numpy(y.T.ravel()[:,None]))[0]
        rows.append(dict(name=name,seed=seed,start=l,n=h-l,m=m,public=example,aligned=correct,ref=ref,
              retie_empty=same,cap=cap,empty_pairs=int(pairs.sum()),equal=int((tie&pairs).sum()),
              neg_higher=int(gt.sum()),neg_lower=int(lt.sum()),broken_rows=int((lt|gt).any(1).sum()),
              rows_over_local_cap=int((d<pairs.sum(1)).sum())))
        if num%(500 if name=='github' else 50)==0:
            print('native',name,seed,num,round(time.perf_counter()-tic,2),flush=True)
    with open(f'native_{name}_{seed}.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(name,seed,'raw head done',sum(r['broken_rows'] for r in rows),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
