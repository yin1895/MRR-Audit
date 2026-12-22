"""Exercise the same expression as the public head, including a final singleton."""
import numpy as np
import torch
from torch import nn
from shapes import score
from shuffle import Controls

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.src_fc=nn.Linear(8,5)
        self.dst_fc=nn.Linear(8,5)
        self.out_fc=nn.Linear(5,1)
    def forward(self,y,m):
        b=len(y)//(2+m)
        u=self.src_fc(y[:b])
        def out(v,p):return self.out_fc(torch.relu(v+self.dst_fc(p)))
        return out(u,y[b:2*b]),out(u.tile(m,1),y[2*b:])

@torch.no_grad()
def test():
    torch.manual_seed(26)
    model=Head().eval()
    for b,m in ((1,3),(49,20),(577,20),(6,1000),(600,20),(265,7)):
        E=torch.randn(b,m+2,8)
        frozen=E.clone()
        c=Controls(model,'test',0)
        y=score(model,E,48,'split')
        for size in (48,600):
            for mode in ('split','swap','joint'):
                z=score(model,E,size,mode)
                assert torch.equal(E,frozen),(b,m,size,mode)
                np.testing.assert_allclose(y,z,atol=1e-5,rtol=0)
        c.step(0,E,np.zeros((b,m+1),bool),y)
        assert len(c.rows)==5 and torch.equal(E,frozen)
        assert max(t['max_abs'] for t in c.rows)<1e-5
    print('Shape, permutation and singleton no-alias checks passed')
if __name__=='__main__':test()
