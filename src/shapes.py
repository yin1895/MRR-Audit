"""Fixed-embedding batched scorer diagnostic. See README.md."""
import csv,sys,time
from pathlib import Path
import torch
import numpy as np
from sthn_control import Histories,model
from batching import intervals
from trace import edges,candidates,test
from roles import detail,write
from shuffle import Controls
from pure import AllEqual

def score(head,E,chunk,mode):
    m=E.shape[1]-2
    ys=[]
    for e in E.split(chunk):
        b=len(e)
        a=e.transpose(0,1).contiguous()
        if mode=='swap':
            # contiguous() may return an alias when b==1. Never mutate E.
            a=a.clone()
            a[[1,2]]=a[[2,1]]
        a=a.view(-1,E.shape[-1])
        if mode=='joint':
            h=head.src_fc(a[:b]).tile(m+1,1)+head.dst_fc(a[b:])
            y=head.out_fc(torch.relu(h)).reshape(m+1,b)
        else:
            p,n=head(a,m)
            y=torch.cat([p,n]).view(m+1,b)
            if mode=='swap':y[[0,1]]=y[[1,0]]
        ys.append(y.T)
    y=torch.cat(ys).cpu().numpy()
    assert y.dtype==np.float32 and np.isfinite(y).all()
    return y

def ranks(y):
    return 2*(y[:,1:]>y[:,:1]).sum(1)+(y[:,1:]==y[:,:1]).sum(1)

@torch.no_grad()
def run(root,name,seed,device='cuda'):
    torch.set_num_threads(2)
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.18 if name=='github' else .40)
    assert name in ('github','software')
    a=edges(root,name);lo=test(a);neg=candidates(root,name,a)
    end=int(np.searchsorted(a[:,0],np.quantile(a[:,0],.70),side='right'))
    net=model(root,device)
    net.load_state_dict(torch.load(root/f'public-sthn-{name}-{seed}-2-0.pt',weights_only=True,map_location=device))
    net.eval()
    g=Histories(a,end,device,0)
    empty=net.base_model(g.eye[:0],g.eye.new_empty((0,)),1,g.offsets[:0])
    tic=time.perf_counter()
    m=neg.shape[1]
    with open(f'native_{name}_{seed}.csv',newline='') as f: native=list(csv.DictReader(f))
    rows=[];role_rows=[];controls=Controls(net.edge_predictor,name,seed)
    identical=AllEqual(seed) if name=="github" else None
    for num,(l,h) in enumerate(intervals(lo,len(a),600)):
        enc=[];known=[]
        for i in range(l,h,48):
            j=min(h,i+48);q=a[i:j];k=neg[i-lo:j-lo]
            z=torch.tensor(np.column_stack([q[:,1:3],k]).ravel(),device=device,dtype=torch.long)
            t=torch.tensor(q[:,0].repeat(m+2),device=device,dtype=torch.long)
            emb,n=g.encode(net,z,t,empty)
            enc.append(emb.view(len(q),m+2,-1))
            known.append(n.view(len(q),m+2)[:,1:]==0)
        E=torch.cat(enc)
        del enc,emb
        frozen=E.clone() if name=='github' else E[:1].clone()
        e=torch.cat(known).cpu().numpy()
        pairs=e[:,:1]&e[:,1:]
        stored={}
        for mode,sizes in [('split',(48,600,32,128)),('swap',(48,600)),('joint',(48,600))]:
            for size in sizes:
                y=score(net.edge_predictor,E,size,mode)
                if identical:identical.step(l,E,e,mode,size,y)
                if mode in ('joint','split') and size in (48,600):
                    role_rows.append(detail(name,seed,l,mode,size,y,e))
                if mode=='split': stored[size]=y
                base=stored[48 if mode=='split' else size]
                x=y[:,1:];p=y[:,:1]
                d=ranks(y)
                gt=(pairs&(x>p));lt=(pairs&(x<p))
                adjusted=d-gt.sum(1)+lt.sum(1)
                ref=np.mean(2./(d+2));same=np.mean(2./(adjusted+2))
                broken=int((lt|gt).any(1).sum())
                if mode=='split' and size==48:
                    old=native[num]
                    assert l==int(old['start']) and h-l==int(old['n'])
                    assert abs(ref-float(old['ref']))<1e-12 and broken==int(old['broken_rows'])
                    assert gt.sum()==int(old['neg_higher']) and lt.sum()==int(old['neg_lower'])
                rows.append(dict(name=name,seed=seed,start=l,n=h-l,m=m,mode=mode,chunk=size,
                       aligned=ref,retie_empty=same,empty_pairs=int(pairs.sum()),
                       neg_higher=int(gt.sum()),neg_lower=int(lt.sum()),broken_rows=broken,
                       over_cap=int((d<pairs.sum(1)).sum()),rank_changed=int((d!=ranks(base)).sum()),
                       score_changed=int((y!=base).sum()),max_abs=float(np.abs(y-base).max()),
                       max_empty_abs=float(np.abs(x-p)[pairs].max(initial=0.))))
        assert torch.equal(E if name=='github' else E[:1],frozen)
        controls.step(l,E,e,stored[48])
        if num%(500 if name=='github' else 30)==0:print('shape',name,seed,num,round(time.perf_counter()-tic,2),flush=True)
    assert len(native)==num+1
    if identical:identical.write()
    controls.save()
    write(role_rows,name,seed)
    if '--roles-only' in sys.argv or '--verify-rerun' in sys.argv:
        # Earlier exploratory code allowed a view to alias the final 1-row chunk.
        # Check every untouched output before writing the repaired sweep.
        with open(f'shapes_{name}_{seed}.csv',newline='') as f:
            original=list(csv.DictReader(f))
            assert len(rows)==len(original)
            altered=[]
            for x,y in zip(rows,original):
                if not all(str(x[k])==y[k] for k in x):
                    altered.append((x['start'],x['mode'],x['chunk']))
                    assert name=='github' and x['start']==int(native[-1]['start'])
                    assert x['mode']=='joint' or (x['mode']=='swap' and x['chunk']==600)
        print(name,seed,'duplicate sweep, changed configurations',altered,flush=True)
    with open(f'shapes_{name}_{seed}.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(name,seed,'shape head done',round(time.perf_counter()-tic,2),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
