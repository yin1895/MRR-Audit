"""Independent integer recount at K=10. Requires only NumPy and the archived files."""
from pathlib import Path
import sys,csv
import numpy as np

COUNTS={'fiqa':(57638,648,220,0),'scifact':(5183,300,277,0),'arguana':(8674,1406,1406,5)}

def require(row,key,value):
    if isinstance(value,(bool,np.bool_)):
        assert row[key]==str(bool(value)),(key,row[key],value)
    else:
        assert abs(float(row[key])-value)<2.e-12,(key,row[key],value)

def check(folder):
    with (folder/'external.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==len(COUNTS) and set(r['task'] for r in rows)==set(COUNTS)
    unit=2520 # lcm(1,...,10)
    for row in rows:
        tag=row['task']
        size,nt,n,nmiss=COUNTS[tag]
        for key,num in zip(('corpus','total','queries','missing'),COUNTS[tag]):require(row,key,num)
        with np.load(folder/f'ext_{tag}.npz',allow_pickle=False) as z:
            x,pool,gold,selfid,bound,stats=[z[k] for k in ('scores','docs','relevant','self_id','cutoff_ties','token_stats')]
        assert x.shape==(n,10,2) and x.dtype==np.float32 and np.isfinite(x).all()
        assert pool.shape==(n,10) and pool.min()>=0 and pool.max()<size
        assert not np.any(pool==selfid[:,None]) and np.all(np.diff(np.sort(pool,axis=1))>0)
        assert gold.shape==(n,) and gold.max()<size and gold.min()>=-1 and (gold==-1).sum()==nmiss
        assert np.all(np.diff(x[:,:,1])<=0) and np.all(x[:,:,1]>=0)
        same=(np.diff(x[:,:,1])==0)
        assert np.all(np.diff(pool)[same]>0)
        assert np.all((bound==0)|(bound==1))
        assert stats[0]==10*n and 0<=stats[2]<=10*n and (stats[1]>512)==(stats[2]>0)
        for k,v in zip(('pairs','max_tokens','truncated'),stats):require(row,k,int(v))
        require(row,'cutoff_ties',int(bound.sum()))
        target=pool==gold[:,None];hit=target.any(axis=1)
        require(row,'hits',int(hit.sum()))
        responses=[];means=[]
        for idx,version in enumerate(('173','174')):
            with np.load(folder/f'ext_tm{version}.npz',allow_pickle=False) as f:
                z=f[tag+'_rr'];m=f[tag+'_means']
            assert z.shape==(n,2,2) and m.shape==(2,2)
            assert np.max(abs(z.astype('f8').mean(0)-m))<1.5e-7
            assert np.all(z[~hit]==0) and np.isfinite(z).all()
            responses.append(z);means.append(m)
        assert np.array_equal(responses[0][:,:,0],responses[0][:,:,1])
        assert np.array_equal(responses[0][:,:,0],responses[1][:,:,1])
        first=np.zeros((n,2),dtype='i8');last=first.copy()
        mask=np.zeros((n,2),dtype=bool)
        for i in np.flatnonzero(hit):
            t=target[i].tolist().index(True)
            for j in (0,1):
                scores=x[i,:,j].tolist();s=scores[t]
                a=1+sum(v>s for v in scores);b=sum(v>=s for v in scores)
                assert any(abs(float(responses[0][i,j,0])-1./r)<5.e-8 for r in range(a,b+1))
                first[i,j]=unit//a;last[i,j]=unit//b
                mask[i,j]=s>0
        assert np.array_equal(responses[0][:,:,0]*mask,responses[1][:,:,0])
        lo=[];hi=[];gaps=[]
        for phase,prefix in enumerate(['before','after']):
            gate=mask if phase else np.ones_like(mask)
            a,b=(last*gate).sum(0),(first*gate).sum(0)
            lo.append(int(a[0]-b[1]));hi.append(int(b[0]-a[1]))
            require(row,prefix+'_lo',lo[-1]/(unit*n))
            require(row,prefix+'_hi',hi[-1]/(unit*n))
            m=means[phase][:,0];gaps.append(m[0]-m[1])
            require(row,prefix,gaps[-1])
            assert lo[-1]/(unit*n)-3.e-7<=gaps[-1]<=hi[-1]/(unit*n)+3.e-7
            for j,name in enumerate(('mini','bm')):require(row,name+'_'+prefix,m[j])
        for j,name in enumerate(('mini','bm')):
            require(row,name+'_affected',int(np.sum(hit & ~mask[:,j])))
            require(row,name+'_masked_unique_first',int(np.sum((last[:,j]==unit)&~mask[:,j])))
            require(row,name+'_target_ties',int(np.sum(first[:,j]!=last[:,j])))
        forced=(lo[0]>0 and hi[1]<0) or (lo[1]>0 and hi[0]<0)
        change=gaps[0]*gaps[1]<0
        require(row,'flip',change);require(row,'forced',forced)
        require(row,'strong',forced and change and min(abs(g) for g in gaps)>=.01)
        print(tag,'queries',n,'in pool',int(hit.sum()),'gaps',*np.round(gaps,6),'robust',forced,'strong',row['strong'])
def check_extras(folder,stack,required=False):
    """Validate the independent index report and repeat the paired resampling."""
    second=folder/'external_index.csv'
    if required or second.exists():
        with second.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
        assert [x['task'] for x in rows]==list(COUNTS)
        for row in rows:
            n,_,q,_=COUNTS[row['task']]
            for key,num in [('queries',q),('candidates',10*q),('scored_pairs',q*n)]:require(row,key,num)
            for k in ('candidate_ids','scores','cutoff_ties','target_ids'):require(row,'identical_'+k,True)
    with (folder/'external_sensitivity.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    import deletion
    with (folder/'deletion.csv').open(encoding='utf8') as f:ds=list(csv.DictReader(f))
    comparison=deletion.report(folder,stack,verbose=False)
    assert len(ds)==len(comparison)
    for a,b in zip(ds,comparison):
        assert a.keys()==b.keys()
        for name,num in b.items():
            if num is None:assert a[name]==''
            elif isinstance(num,str):assert a[name]==num
            else:require(a,name,num)
    if required or (folder/'external_controls.csv').exists():
        import external_controls
        external_controls.check(folder)
    from external_sensitivity import run
    reference=run(folder,stack)
    assert [r['task'] for r in rows]==[r['task'] for r in reference]
    for r,v in zip(rows,reference):
        assert r.keys()==v.keys()
        for name,num in v.items():
            if name!='task':require(r,name,num)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    here=Path(__file__).resolve().parent
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else here
    check(folder)
    check_extras(folder,folder if (folder/'ir_tm173.npz').exists() else here,required='--require-controls' in sys.argv[2:])
