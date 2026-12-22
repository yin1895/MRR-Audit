"""Repeat both sampled streams chronologically without resetting between batches."""
import argparse,contextlib,tempfile
from pathlib import Path
import torch
import numpy as np
from full_native import context,setup,blocks,stream,hashes,edges,candidates,test_start,TAG,write

class Sequential:
    def __init__(self,engine):
        self.engine=engine
        self.engine.reset()
    def reset(self):
        # Deliberately preserve the public sampler's state across the next group.
        pass
    def sample(self,*args):self.engine.sample(*args)
    def get_ret(self):return self.engine.get_ret()

@torch.inference_mode()
def replay(cache,out):
    torch.set_num_threads(2)
    a=edges(cache,TAG)
    neg=candidates(cache,TAG,a)
    lo=test_start(a)
    seq,_=blocks(a)
    ns,base=context(cache)
    g=setup(cache,ns,base,a)
    sequential(ns,g,a,neg,lo,seq,out/'native_state.csv')


def sequential(ns,g,a,neg,lo,seq,file):
    assert np.all(np.diff(a[lo:lo+len(neg),0].astype('f8'))>=0)
    rows=[]
    for mode in (False,True):
        sampler=Sequential(ns['get_parallel_sampler'](g,50)[0])
        total=0
        for i,(l,r) in enumerate(seq):
            x,s,n=stream(ns,a[l:r],neg[l-lo:r-lo],mode,sampler)
            h=hashes(x,s)
            rows.append(dict(index=i,start=l,n=r-l,layout=('aligned' if mode else 'released'),
                    runs=n,roots=len(s),edges=int(s.sum()),kept=x[2],
                    **dict(zip(('features','time','count','position','history_lengths'),h))))
            total+=len(s)
            if not i%20 or i==len(seq)-1:print(mode,i,total,flush=True)
            del x,s
        assert total==1002*len(neg)
    write(file,rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path.cwd())
    a=p.parse_args()
    dest=a.out.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    cache=a.cache.resolve()
    with tempfile.TemporaryDirectory(dir=cache) as f,contextlib.chdir(f):
        replay(cache,dest)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main()
