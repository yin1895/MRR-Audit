"""Execute the unmodified RetrievalMRR classes from two adjacent PyPI wheels."""
from pathlib import Path
from itertools import combinations
import hashlib,sys,zipfile,subprocess,csv
import numpy as np
from ir_inputs import SCORERS
from ir_neural import NAMES
RELEASES={'1.7.3':'7b6fd43e92f0a1071c8bcb029637f252b0630699140a93ed8817ce7afe9db34e',
          '1.7.4':'9298ad0e893b0cf2956bee95b0f7eecdc65205ab84ddb4f6762eff157c240518'}

def wheel(cache,ver):
    name=f'torchmetrics-{ver}-py3-none-any.whl'
    d=cache/'extra'/'tm-earlier'
    d.mkdir(exist_ok=True,parents=True)
    target=d/name
    if not target.exists():
        import requests
        meta=requests.get(f'https://pypi.org/pypi/torchmetrics/{ver}/json',timeout=30)
        meta.raise_for_status()
        file=next(u for u in meta.json()['urls'] if u['filename']==name)
        assert file['digests']['sha256']==RELEASES[ver]
        raw=requests.get(file['url'],timeout=90)
        raw.raise_for_status()
        if hashlib.sha256(raw.content).hexdigest()!=RELEASES[ver]:raise ValueError(name)
        target.write_bytes(raw.content)
    if hashlib.sha256(target.read_bytes()).hexdigest()!=RELEASES[ver]:raise ValueError(name)
    return target.resolve()

def get(ver):return 'ir_tm'+ver.replace('.','')+'.npz'

def run_class(cache,ver,base):
    file=wheel(cache,ver)
    sys.path.insert(0,str(file))
    import torch,torchmetrics
    from ir_compare import recorded_scores
    assert torchmetrics.__version__==ver and str(file) in str(torchmetrics.__file__)
    torch.set_num_threads(2)
    with np.load(base/'ir_modern.npz',allow_pickle=False) as f:
        tags=f['names'];x=f['scores'][:,:,0];checks=f['rr']
    with np.load(base/'ir_stack.npz',allow_pickle=False) as f:ptr=f['indptr'].astype('i8')
    numbers=[];rr=[]
    for i,name in enumerate(tags):
        result=[recorded_scores(x[:,i],ptr,k) for k in (10,0)]
        numbers.append([t[0] for t in result])
        rr.append(np.column_stack([t[1] for t in result]))
        print('Raw',ver,name,*np.round(numbers[-1],7),flush=True)
    vals=np.stack(rr,axis=1)
    assert np.array_equal(vals,checks[:,:,:,int(ver=='1.7.3')])
    np.savez_compressed(get(ver),names=tags,rr=vals,totals=np.array(numbers))

def table(name,rows):
    with open(name+'.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def calculate(base):
    with np.load(base/'ir_modern.npz',allow_pickle=False) as f:
        tags=list(map(str,f['names']));x=f['scores'][:,:,0];vals=f['output'];current=f['totals'][:,:,0]
    assert tuple(tags)==NAMES+SCORERS
    with np.load(base/'ir_stack.npz',allow_pickle=False) as f:ptr=f['indptr'].astype('i8')
    outputs=[];audit=[]
    for v in RELEASES:
        with np.load(get(v),allow_pickle=False) as f:
            assert list(f['names'])==tags
            outputs.append(f['totals'])
            audit.append(f['rr'])
    assert np.array_equal(current,outputs[1])
    alive=x[ptr[:-1]]>0
    assert np.array_equal(np.where(alive[:,:,None],audit[0],0.),audit[1])
    z=np.repeat(x[ptr[:-1]],np.diff(ptr),axis=0)
    eq=np.add.reduceat((z==x).astype('i4'),ptr[:-1],axis=0)
    gt=np.add.reduceat((x>z).astype('i4'),ptr[:-1],axis=0)
    rows=[];pairs=[]
    for j,k in enumerate((10,0)):
        lo=vals[:,:,j,1];hi=vals[:,:,j,0]
        lower=np.stack([lo.mean(0),(lo*alive).mean(0)])
        upper=np.stack([hi.mean(0),(hi*alive).mean(0)])
        for i,name in enumerate(tags):
            rows.append(dict(model=name,cutoff=k,before=outputs[0][i,j],after=outputs[1][i,j],
              latest=current[i,j],before_lo=lower[0,i],before_hi=upper[0,i],
              after_lo=lower[1,i],after_hi=upper[1,i],
              changed=int((audit[0][:,i,j]!=audit[1][:,i,j]).sum()),
              removed_unique_first=int(((eq[:,i]==1)&(gt[:,i]==0)&~alive[:,i]).sum())))
        for i,h in combinations(range(len(tags)),2):
            raw,after=(a[i,j]-a[h,j] for a in outputs)
            p=lower[:,i]-upper[:,h];q=upper[:,i]-lower[:,h]
            clear=(p[0]>0 and q[1]<0) or (q[0]<0 and p[1]>0)
            unique=(eq[:,i]==1)&(eq[:,h]==1)
            a,b=[np.mean(v[unique,i,j].astype('f8')-v[unique,h,j].astype('f8')) for v in audit]
            pairs.append(dict(A=tags[i],B=tags[h],cutoff=k,before=raw,after=after,
                strong=raw*after<0 and min(abs(raw),abs(after))>=.01,
                before_lo=p[0],before_hi=q[0],after_lo=p[1],after_hi=q[1],
                flips_all_tie_rules=clear,no_target_ties=int(unique.sum()),unique_before=a,unique_after=b))
            if clear:print('All tie rules',k,tags[i],tags[h],*np.round([p[0],q[0],p[1],q[1]],6),
                           'unique',unique.sum(),round(a,6),round(b,6))
    table('ir_versions',rows);table('ir_version_pairs',pairs)
def main(cache,base):
    a,b=[wheel(cache,v) for v in RELEASES]
    with zipfile.ZipFile(a) as x,zipfile.ZipFile(b) as y:
        for name in ('retrieval/base.py','retrieval/reciprocal_rank.py'):
            name='torchmetrics/'+name
            assert x.read(name)==y.read(name)
        path='torchmetrics/functional/retrieval/reciprocal_rank.py'
        steps=lambda f:[s.strip() for s in f.read(path).decode().splitlines() if s.strip()]
        code=steps(y)
        code.remove('target = torch.where(preds > 0, target, torch.zeros_like(target))')
        assert code==steps(x)
    for version in RELEASES:
        subprocess.run([sys.executable,'-u','-X','utf8',str(Path(__file__).resolve()),
                         str(cache),str(base),version],check=True)
    calculate(base)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    cache=Path(sys.argv[1]).resolve()
    base=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else Path.cwd()
    if len(sys.argv)==4:run_class(cache,sys.argv[3],base)
    else:main(cache,base)
