"""Post-tail intervention on the linked evaluation path, with the encoder output frozen."""
import numpy as np
import torch
from copy import deepcopy
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from repair import reciprocal
from roles import identical

@torch.inference_mode()
def diagnostics(net,h,hist,b,y):
    w=y.shape[1]-1
    assert h.shape==(b*(w+2),100) and y.shape==(b,1+w)
    empty=hist.reshape(w+2,b).T[:,1:]==0
    role=empty&empty[:,:1]
    role[:,0]=True
    xf=h[b:].view(w+1,b,100).transpose(0,1)
    equal=(xf.view(torch.int32)==xf[:,:1].view(torch.int32)).all(-1).numpy()
    assert equal[:,0].all()
    supplied=role&equal
    broken=(y!=y[:,:1])
    group=identical(y,supplied)
    k=supplied.sum(1)
    cap=2/(1+k)
    peers=(role.sum(1)-1)
    cpu=net.edge_predictor
    all_scores=cpu.out_fc(torch.relu(cpu.src_fc(h[:b]).tile(w+1,1)+cpu.dst_fc(h[b:])))
    joint=all_scores.numpy().reshape(w+1,b).T
    # Repeat exactly the same learned map with all layers upcast.
    full64=torch.cat(deepcopy(cpu).double()(h.double(),w)).float().numpy().reshape(w+1,b).T
    def nbroken(s):return np.sum((s!=s[:,:1])&supplied,axis=1)
    # Use no label: for every row (also when the positive has a history),
    # partition empty slots by the exact vector entering the head.
    projected=y.copy()
    first=empty.argmax(1)
    fp=xf.view(torch.int32)
    eq0=(fp==fp[torch.arange(b),torch.from_numpy(first)][:,None]).all(-1).numpy()
    extra=(empty&~eq0).any(1)
    for i in range(b):
        ids=np.flatnonzero(empty[i])
        if len(ids)<2:continue
        if not extra[i]:
            projected[i,ids]=np.mean(y[i,ids],dtype='f8')
        else:
            _,inv=np.unique(fp[i,ids].numpy(),axis=0,return_inverse=True)
            for z in np.unique(inv):
                kx=ids[inv==z]
                projected[i,kx]=np.mean(y[i,kx],dtype='f8')
    assert not nbroken(projected).any()
    z=np.stack([group.fixed,group.uniform,group.minimum,group.maximum,cap,group.ceiling,
                k-1,peers,nbroken(y),reciprocal(joint),nbroken(joint),
                reciprocal(full64),nbroken(full64),np.max(np.abs(y-joint),axis=1),
                np.max(np.abs(y-full64),axis=1),reciprocal(projected),extra.astype(int),
                np.max(np.abs(y-projected),axis=1)],axis=-1)
    assert np.isfinite(z).all() and np.array_equal((group.fixed>cap)&(nbroken(y)==0),np.zeros(b,bool))
    return z

KEYS=('fixed','uniform','min','max','cap_equal','perm_cap','equal_peers','empty_peers','split_broken',
      'joint','joint_broken','double','double_broken','joint_logit_max','double_logit_max','projected','nonidentical_empty','projected_logit_max')
