"""Portable NumPy archives for the six local STHN fits. No model code is serialized."""
from pathlib import Path
import hashlib,sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def available(name,seed):
    file=HERE/f'weights_{name}_{seed}.npz'
    sums={r.split()[1]:r.split()[0] for r in (HERE/'weights.sha256').read_text(encoding='ascii').splitlines()}
    if digest(file)!=sums[file.name]:raise ValueError('parameter archive checksum mismatch')
    with np.load(file,allow_pickle=False) as d:
        return {k:torch.from_numpy(d[k]) for k in d.files}

def run(root,mode):
    if mode not in ('export','restore','verify'):raise ValueError('export, restore or verify')
    checks=[]
    for tag in ('software','github'):
        for seed in (123,124,125):
            cache=root/f'public-sthn-{tag}-{seed}-2-0.pt'
            file=HERE/f'weights_{tag}_{seed}.npz'
            if mode=='export':
                if file.exists():raise FileExistsError(file)
                state=torch.load(cache,map_location='cpu',weights_only=True)
                arrays={k:v.detach().numpy() for k,v in state.items()}
                assert all(v.dtype.kind in 'ifu' and np.isfinite(v).all() for v in arrays.values())
                np.savez_compressed(file,**arrays)
                checks.append(f'{digest(file)}  {file.name}')
            else:
                state=available(tag,seed)
                if mode=='restore' and not cache.exists():
                    if (root/f'assembly-progress-{tag}-{seed}.csv').exists():
                        raise ValueError('use a fresh cache for a recorded fit')
                    torch.save(state,cache)
                after=torch.load(cache,map_location='cpu',weights_only=True)
                if after.keys()!=state.keys() or not all(torch.equal(v,after[k]) for k,v in state.items()):
                    raise ValueError('different fit in cache, use an empty cache')
            print(mode,tag,seed,len(state),'arrays',sum(t.numel() for t in state.values()),'entries')
    if checks:
        with (HERE/'weights.sha256').open('x',encoding='ascii',newline='\n') as f:f.write('\n'.join(checks)+'\n')
        run(root,'verify')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    run(Path(sys.argv[1]),sys.argv[2])
