"""Replay small identical-input examples. Defaults to the archived scores, NumPy only.
Use --device cpu or --device cuda to recompute with the saved layer weights.
Different kernels can change the outcome. A machine with exact ties can pass.
"""
from pathlib import Path
import argparse,csv,hashlib
import numpy as np
from repair import reciprocal

HERE=Path(__file__).resolve().parent

def replay(src,dst,seed,slot,device,weights):
    import torch
    from torch.nn import functional as F
    if device=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    w=weights/f'weights_github_{seed}.npz'
    hashes={r.split()[1]:r.split()[0] for r in (weights/'weights.sha256').read_text(encoding='ascii').splitlines()}
    if hashlib.sha256(w.read_bytes()).hexdigest()!=hashes[w.name]:
        raise ValueError('incorrect layer file')
    with np.load(w,allow_pickle=False) as f:
        layers={s.split('edge_predictor.')[1]:torch.as_tensor(f[s],device=device) for s in f.files
                if s.startswith('edge_predictor.')}
    def layer(a,key,wide):
        typ=torch.float64 if wide else torch.float32
        return F.linear(a.to(typ),layers[key+'.weight'].to(typ),layers[key+'.bias'].to(typ))
    for count in (48,600):
        S=torch.tensor(src,device=device).repeat(count,1)
        X=torch.tensor(dst,device=device).repeat(21*count,1)
        for mode in ('split','joint','head64'):
            wide=mode=='head64'
            u=layer(S,'src_fc',wide)
            def out(x):
                t=u.tile(len(x)//count,1)+layer(x,'dst_fc',wide)
                return layer(torch.relu(t),'out_fc',wide)
            if mode=='joint':r=out(X)
            else:r=torch.cat([out(X[:count]),out(X[count:])])
            y=r.float().reshape(21,count)[:,slot].cpu().numpy()
            yield device,mode,count,y

def run(root,device):
    records=[]
    for seed in (123,124,125):
        ex=root/f'example_{seed}.npz'
        with np.load(ex,allow_pickle=False) as f:
            src,dst,base=f['src'],f['dst'],f['observed']
            slot=int(f['slot'])
            assert src.shape==dst.shape==(100,) and base.shape==(21,)
            assert int(f['seed'])==seed and 0<=slot<48
            assert np.isfinite(src).all() and np.isfinite(dst).all() and np.isfinite(base).all()
        results=[('recorded','split',48,base)]
        for dev in device:results.extend(replay(src,dst,seed,slot,dev,HERE))
        for dev,mode,n,y in results:
            assert y.shape==(21,)
            row=dict(seed=seed,device=dev,mode=mode,chunk=n,slot=slot,
                      target=float(y[0]),opponent_min=float(y[1:].min()),opponent_max=float(y[1:].max()),
                      span=float(np.ptp(y)),same_as_recorded=bool(np.array_equal(y,base)),
                      rr=float(reciprocal(y[None,:])[0]),tie_reference=1/11)
            records.append(row)
            print(seed,dev,mode,n,'RR %.8f; span %.9g; matches record %s'%
                  (row['rr'],row['span'],row['same_as_recorded']))
    return records

if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--device',action='append',choices=['cpu','cuda'],default=[])
    arg.add_argument('--data',type=Path,default=HERE)
    arg.add_argument('--save',type=Path)
    a=arg.parse_args()
    records=run(a.data,a.device)
    if a.save:
        with a.save.open('x',newline='') as h:
            w=csv.DictWriter(h,fieldnames=records[0]);w.writeheader();w.writerows(records)
