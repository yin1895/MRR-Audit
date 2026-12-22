"""Replay the two published TorchMetrics classes on the frozen BEIR lists."""
from pathlib import Path
import sys,subprocess,csv
import numpy as np
from ir_versions import RELEASES,wheel,table
from external import DATA

def loaded(folder,tag):
    with np.load(folder/('ext_'+tag+'.npz'),allow_pickle=False) as f:
        return f['scores'],f['docs']==f['relevant'][:,None],f['token_stats'],f['cutoff_ties']

def run(cache,ver,folder):
    path=wheel(cache,ver)
    sys.path.insert(0,str(path))
    import torch,torchmetrics
    from torchmetrics.retrieval import RetrievalMRR
    assert str(path) in str(torchmetrics.__file__) and torchmetrics.__version__==ver
    torch.set_num_threads(2)
    all_values={}
    for tag in DATA:
        x,rel,stats,_=loaded(folder,tag)
        y=torch.tensor(rel.astype('i8').ravel())
        ids=torch.arange(len(rel)).repeat_interleave(10)
        def invoke(a):
            log=[]
            def capture(v,dim=None):
                log.append(v.detach().cpu().numpy().copy())
                return v.mean() if dim is None else v.mean(dim=dim)
            args=dict(top_k=10,empty_target_action='neg')
            pred=torch.tensor(a.ravel().copy())
            metric=RetrievalMRR(**args,aggregation=capture)
            metric.update(pred,y,indexes=ids)
            avg=float(metric.compute())
            usual=RetrievalMRR(**args)
            usual.update(pred,y,indexes=ids)
            assert avg==float(usual.compute()) and len(log)==1 and len(log[0])==len(rel)
            return avg,log[0]
        totals=np.zeros((2,2));values=np.zeros((len(rel),2,2),dtype='f4')
        for i in (0,1):
            raw=x[:,:,i]
            mapped=np.stack([np.unique(row,return_inverse=True)[1]+1 for row in raw])
            mapped=(mapped/mapped.max(axis=1,keepdims=True)).astype('f4')
            assert np.array_equal(np.sign(raw[:,None,:]-raw[:,:,None]),
                                  np.sign(mapped[:,None,:]-mapped[:,:,None]))
            for p,a in enumerate((raw,mapped)):
                totals[i,p],values[:,i,p]=invoke(a)
        print(ver,tag,'raw MRR',totals[:,0],'positive',totals[:,1],flush=True)
        all_values[tag+'_rr']=values
        all_values[tag+'_means']=totals
    np.savez_compressed('ext_tm'+ver.replace('.','')+'.npz',**all_values)

def summarize(folder):
    from rank_report import audit
    rows=[]
    for tag,(_,n,total,nq,missing) in DATA.items():
        x,hit,stats,btie=loaded(folder,tag)
        answers=[];readouts=[]
        for ver in RELEASES:
            with np.load('ext_tm'+ver.replace('.','')+'.npz',allow_pickle=False) as f:
                answers.append(f[tag+'_rr'])
                readouts.append(f[tag+'_means'])
        older,changed=answers
        assert np.array_equal(older[:,:,0],older[:,:,1])
        assert np.array_equal(older[:,:,1],changed[:,:,1])
        assert np.array_equal(older[:,:,0]*((x*hit[:,:,None]).sum(1)>0),changed[:,:,0])
        got=hit.any(1);n_in=int(got.sum());p=np.arange(0,n_in*10+1,10,dtype='i8')
        assert np.all(older[~got]==0) and np.all(changed[~got]==0)
        report=audit(x[got].reshape(-1,2),p,hit[got].argmax(1),10)
        a,b=[t[:,0] for t in readouts]
        first,second=a[0]-a[1],b[0]-b[1]
        certificate=report['independent']
        (l0,h0),(l1,h1)=[(z['low']*n_in/nq,z['high']*n_in/nq) for z in
             [certificate['unfiltered'],certificate['mask_nonpositive']]]
        forced=certificate['forced_reversal']
        strong=forced and first*second<0 and min(abs(first),abs(second))>=.01
        print(tag,nq,n_in,'gaps',round(first,6),round(second,6),'intervals',l0,h0,l1,h1,
              'robust',forced,'strong',strong,flush=True)
        rows.append(dict(task=tag,corpus=n,total=total,queries=nq,missing=missing,hits=n_in,cutoff_ties=btie.sum(),
                  pairs=stats[0],max_tokens=stats[1],truncated=stats[2],
                  mini_before=a[0],mini_after=b[0],bm_before=a[1],bm_after=b[1],
                  before=first,after=second,before_lo=l0,before_hi=h0,after_lo=l1,after_hi=h1,
                  mini_affected=np.count_nonzero(older[:,0,0]!=changed[:,0,0]),
                  bm_affected=np.count_nonzero(older[:,1,0]!=changed[:,1,0]),
                  mini_masked_unique_first=report['A']['masked_strict_first'],
                  bm_masked_unique_first=report['B']['masked_strict_first'],
                  mini_target_ties=report['A']['tied_target'],bm_target_ties=report['B']['tied_target'],
                  flip=bool(first*second<0),forced=forced,strong=bool(strong)))
    table('external',rows)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    cache=Path(sys.argv[1]).resolve()
    folder=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else Path.cwd()
    if len(sys.argv)==4:run(cache,sys.argv[3],folder)
    else:
        for ver in RELEASES:
            subprocess.run([sys.executable,'-u','-X','utf8',str(Path(__file__).resolve()),
                            str(cache),str(folder),ver],check=True)
        summarize(folder)
