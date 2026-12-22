"""Portable reference for one-positive grouped scoring and query-weighted MRR.
Adapter for a head that scores the first B sources against blocks of B destinations.
No training code or framework-specific state is changed.
"""
import numpy as np
from dataclasses import dataclass

def inputs(src,dst,when,neg):
    src,dst,when,neg=map(np.asarray,(src,dst,when,neg))
    B=len(src)
    if B==0 or src.shape!=dst.shape or src.shape!=when.shape or src.ndim!=1:
        raise ValueError('aligned, nonempty vectors required')
    if neg.ndim!=2 or neg.shape[0]!=B or neg.shape[1]==0:
        raise ValueError('one negative list per query required')
    if np.any(neg==dst[:,None]):raise ValueError('target also present as a negative')
    if any(a.dtype.kind not in 'iu' for a in (src,dst,neg)):
        raise ValueError('expected integer node IDs')
    m=neg.shape[1]
    nodes=np.concatenate((src,dst,neg.T.ravel()))
    if nodes.dtype.kind not in 'iu':raise ValueError('integer ID precision risk')
    times=np.tile(when,2+m)
    owner=np.tile(np.arange(B),2+m)
    slot=np.repeat(np.arange(-1,m+1),B)
    return nodes,times,owner,slot,m

def unpack(pred,B,m):
    x=np.asarray(pred)
    if B<1 or m<1 or x.shape not in ((B*(m+1),),(B*(m+1),1)):
        raise ValueError('wrong number or shape of logits')
    x=x.reshape(m+1,B).T
    if not np.isfinite(x).all():raise ValueError('nonfinite logits')
    return x

def reciprocal(scores,tie='average'):
    x=np.asarray(scores)
    if x.ndim!=2 or not x.shape[0] or x.shape[1]<2:raise ValueError('expected [B,1+m]')
    if not np.isfinite(x).all():raise ValueError('nonfinite logits')
    p=x[:,0,None];n=x[:,1:]
    d=(n>p).sum(1).astype(np.float64)
    if tie=='average':d+=.5*(n==p).sum(1)
    elif tie=='pessimistic':d+=(n==p).sum(1)
    elif tie!='optimistic':raise ValueError('unsupported tie convention')
    return 1./(1.+d)

def head_scores(src,dst,when,neg,score):
    nodes,times,owner,slot,m=inputs(src,dst,when,neg)
    # Check these tags at the boundary of a vectorized sampler if it reorders
    # its roots. Actual sampler semantics and time visibility require other tests.
    pred=score(nodes,times,m)
    return unpack(pred,len(src),m)

def ragged(src,dst,when,neg,score):
    """Group by actual width, preserve query order. Only for stateless scoring."""
    if len(src)!=len(neg) or len(src)!=len(dst) or len(src)!=len(when) or len(src)==0:
        raise ValueError('missing or empty queries')
    lengths=np.asarray([len(a) for a in neg])
    out=np.empty(len(src),'f8')
    for m in np.unique(lengths):
        j=np.flatnonzero(lengths==m)
        y=head_scores(np.asarray(src)[j],np.asarray(dst)[j],np.asarray(when)[j],
                      np.stack([neg[i] for i in j]),score)
        out[j]=reciprocal(y)
    return out

@dataclass
class Mean:
    total:float=0.
    count:int=0
    def update(self,x):
        r=np.asarray(x,dtype=np.float64)
        if r.ndim!=1 or not np.isfinite(r).all() or (r<0).any() or (r>1).any():
            raise ValueError('invalid per-query reciprocals')
        self.total+=float(r.sum());self.count+=len(r)
    def result(self):
        if not self.count:raise ValueError('no queries')
        return self.total/self.count

def demo():
    def echo(nodes,times,m):
        b=len(nodes)//(m+2)
        return np.tile(nodes[:b],m+1)+2*nodes[b:]
    vals=ragged([1,3,2],[3,2,8],[1,2,3],[[5],[1,3],[1]],echo)
    np.testing.assert_allclose(vals,[.5,.5,1])
    a=Mean();a.update(vals[:2]);a.update(vals[2:]);assert a.result()==2/3
    for bad in (lambda:unpack(np.ones(4),2,2),lambda:reciprocal([[1,np.nan]]),
                lambda:inputs([0],[2],[1],[[1,2]]),lambda:Mean().result()):
        try:bad()
        except ValueError:continue
        raise AssertionError('missing input validation')
    print('unequal widths, mean, validation checks pass')
if __name__=='__main__':demo()
