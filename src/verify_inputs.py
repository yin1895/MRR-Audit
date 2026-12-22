"""Recheck public input integrity and execute the repair through the real prediction head."""
from pathlib import Path
import sys,csv
import numpy as np
import polars as pl
import torch
from trace import edges,candidates,test,verify
from bridge import Bridge
from repair import inputs,unpack,reciprocal,head_scores
from batching import intervals

@torch.no_grad()
def verify_dataset(root,name):
    for suffix in ('_edgelist.csv','_test_ns.pkl','_nodetype.csv'):
        verify(root/('thgl-'+name+suffix))
    data=edges(root,name)
    ts,u,v,r=data.T
    types=np.load(root/('thgl-'+name+'-types.npy'))
    # The public files happen to use first-occurrence order. If this ever changes,
    # the metadata must be renumbered too.
    ids=data[:,1:3].ravel()
    positions=np.full(len(types),len(ids),'i4')
    for i in range(0,len(ids),1_000_000):
        np.minimum.at(positions,ids[i:i+1_000_000],np.arange(i,min(len(ids),i+1_000_000),dtype='i4'))
    assert positions[-1]<len(ids) and (np.diff(positions)>0).all()
    del ids,positions
    fp=root/('thgl-'+name+'_edgelist.csv')
    src=pl.read_csv(fp,schema_overrides=[pl.Int32]*4).to_numpy(order='c')
    assert np.array_equal(src,data)
    del src
    lo=test(data)
    q=np.searchsorted(ts,np.quantile(ts,.70),side='right')
    assert ts[q-1]<ts[q] and ts[lo-1]<ts[lo]
    z=candidates(root,name,data)
    assert len(z)==len(data)-lo
    m=z.shape[1]
    assert z.min()>=0 and z.max()<len(types)
    ref=Bridge(root,name)
    ref.echo(np.ones(22,'f4'))
    shapes=set()
    for l,h in intervals(lo,len(data),600):
        k=z[l-lo:h-lo]
        assert not (v[l:h,None]==k).any()
        B=h-l
        if B in shapes:continue
        shapes.add(B)
        def featurize(a):return (a%4096).astype('f4')
        tx=ts[l:h];sx=u[l:h];yx=v[l:h]
        nodes,times,owner,slot,mm=inputs(sx,yx,tx,k)
        assert mm==m and len(nodes)==len(times)==B*(m+2)
        assert np.array_equal(tx[owner],times)
        assert np.array_equal(k[owner[2*B:],slot[2*B:]-1],nodes[2*B:])
        def actual(n,t,width):
            _,y,_=ref.model([],width,torch.from_numpy(featurize(n)[:,None]))
            return y.numpy()
        logits=head_scores(sx,yx,tx,k,actual)
        exact=featurize(sx)[:,None]+2*featurize(np.column_stack([yx,k]))
        np.testing.assert_array_equal(logits,exact)
        score=reciprocal(logits).mean()
        dd=abs(score-ref.aligned(logits[:,0],logits[:,1:]))
        assert dd<5e-7
        yield dict(data=name,events=len(data),train=q,test=len(z),nodes=len(types),
            first_index=lo,B=B,m=m,identity_ids=True,proper_slots=True,
            matched_logits=logits.size,aligned_abs=float(dd))
if __name__=='__main__':
    root=Path(sys.argv[1]);rows=[]
    for s in ('software','github'):
        rows.extend(verify_dataset(root,s))
        print(s,'shapes checked',len(rows))
    with open('inputs.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
