"""Fetch the same FB15k-237 files as the published TorchDrug dataset class."""
from pathlib import Path
import requests,hashlib,sys
BASE='https://raw.githubusercontent.com/DeepGraphLearning/KnowledgeGraphEmbedding/2e440e0f9c687314d5ff67ead68ce985dc446e3a/data/FB15k-237/'
PARTS={'train':'c05b87b9ac00f41901e016a2092d7837','valid':'6a94efd530e5f43fcf84f50bc6d37b69','test':'f5bdf63db39f455dec0ed259bb6f8628'}
def obtain(root):
    d=root/'fb237';d.mkdir(exist_ok=True,parents=True)
    rows=[]
    for part,h in PARTS.items():
        p=d/(part+'.txt')
        if not p.exists():
            r=requests.get(BASE+p.name,timeout=45)
            r.raise_for_status();p.write_bytes(r.content)
        buf=p.read_bytes()
        assert hashlib.md5(buf).hexdigest()==h
        rows.append(hashlib.sha256(buf).hexdigest()+'  '+p.name)
    path=Path(__file__).with_name('fb_data.sha256')
    data='\n'.join(rows)+'\n'
    if path.exists():assert path.read_text()==data
    else:path.write_text(data,encoding='ascii',newline='\n')
    return d

def data(root):
    d=obtain(root)
    import numpy as np
    nodes={};kinds={}
    def read(p):
        rows=[]
        for line in p.read_text().splitlines():
            u,r,v=line.split('\t')
            rows.append((nodes.setdefault(u,len(nodes)),nodes.setdefault(v,len(nodes)),kinds.setdefault(r,len(kinds))))
        return np.asarray(rows,dtype='i8')
    t,v,e=[read(d/(x+'.txt')) for x in PARTS]
    assert (len(t),len(v),len(e),len(nodes),len(kinds))==(272115,17535,20466,14541,237)
    return t,v,e,len(nodes),len(kinds)
if __name__=='__main__':print([getattr(x,'shape',x) for x in data(Path(sys.argv[1]))])
