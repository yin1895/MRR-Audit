"""Fresh STHN fit from processed inputs, bypassing every checkpoint.

Use the GPU environment after the trace preparation steps in reproduce.py.
The saved parameter and buffer arrays can be compared with compare_npz.py.
"""
from pathlib import Path
import argparse
import numpy as np

def refit(cache, name, seed, out):
    import torch
    from sthn_control import Histories, model, train
    from trace import edges
    target=out/f'weights_{name}_{seed}.npz'
    if target.exists():raise FileExistsError(target)
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(seed)
    events=edges(cache,name)
    end=int(np.searchsorted(events[:,0],np.quantile(events[:,0],.70),side='right'))
    assert end=={'software':1042866,'github':12249711}[name]
    net=model(cache,'cuda')
    history=Histories(events,end,'cuda',0)
    history.check(events)
    print('Training from initialization',name,seed,end,flush=True)
    train(net,history,events,end,2,seed,cache,name)
    arrays={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    assert all(x.dtype.kind in 'ifu' and np.isfinite(x).all() for x in arrays.values())
    # No prior model states are read and the trace cache receives no new fit.
    out.mkdir(exist_ok=True,parents=True)
    with target.open('xb') as f:np.savez_compressed(f,**arrays)
    print('Saved',target.name,len(arrays),sum(v.size for v in arrays.values()),flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('name',choices=('software','github'))
    p.add_argument('seed',type=int,choices=(123,124,125))
    p.add_argument('out',type=Path)
    a=p.parse_args()
    refit(a.cache.resolve(),a.name,a.seed,a.out.resolve())
