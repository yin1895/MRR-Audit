"""Offline audit from the archived prediction and response arrays. NumPy only.

Use --write in a clean directory to regenerate the CSV summaries or --check
to compare with the archived versions. Bootstrap resamples preserve model,
version and depth pairing. The second discounted utility is hypothetical.
"""
import csv, argparse
from pathlib import Path
from itertools import combinations
import numpy as np
from depth import HERE, DATA, TASKS, VIEWS, DEPTHS
from depth_versions import load, named, METHODS

SCALE=2520
H=np.array([0]+[SCALE//j for j in range(1,11)]+[0],dtype='i8')
DISCOUNT=np.array([0.]+[1/np.log2(j+1) for j in range(1,11)])
REPS=10000
PRIMARY=('mini','bm25')

def h(r):return H[np.clip(r,0,11)]

def units(rr):
    a=np.rint(rr.astype('f8')*SCALE).astype('i8')
    assert np.array_equal((a/SCALE).astype(rr.dtype),rr)
    assert np.isin(a,H).all()
    return a
def alternative(arr):
    index=np.zeros_like(arr)
    for j in range(1,11):index[arr==H[j]]=j
    return DISCOUNT[index]
def bounds(scores,docs,rel):
    hits=(docs==rel[:,None])
    assert (hits.sum(1)<=1).all()
    live=hits.any(1)
    x=np.where(hits,scores,0.).sum(1)
    g=(scores>x[:,None]).sum(1)
    e=(scores==x[:,None]).sum(1)
    id_rank=g+((scores==x[:,None])&(docs<rel[:,None])).sum(1)+1
    return dict(valid=live,gt=g,eq=e,positive=x>0,x=x,
                lo=h(g+e)*live,hi=h(g+1)*live,doc=h(id_rank)*live)

def compare_sigmoid(x,y,docs,target):
    assert x.shape==y.shape and y.dtype==x.dtype and y.min()>0 and y.max()<=1.
    a=b=total=affected=rev=0
    # Enumerate unordered pairs in bounded memory.
    for j in range(0,len(x),64):
        old=x[j:j+64];new=y[j:j+64]
        pos=docs[j:j+64]==target[j:j+64,None]
        ob=np.sign(old[:,:,None]-old[:,None,:]);nb=np.sign(new[:,:,None]-new[:,None,:])
        changes=(ob!=nb)
        marked=changes&pos[:,:,None]
        a+=changes.any((1,2)).sum();b+=marked.any((1,2)).sum()
        total+=changes.sum()//2;affected+=marked.sum()
        rev+=((ob*nb)<0).sum()//2
    return dict(sigmoid_lists=a,sigmoid_target_lists=b,sigmoid_pairs=total,sigmoid_target_pairs=affected,
                sigmoid_strict_reversals=rev)

def retrieval_range(v,depth,tag,b,target,cut,mask):
    """Conservative over BM25 cut ties. Scores for unchanged items held fixed.

    For a newly included item with no measured score, allow arbitrary scores.
    Exact retrieval rank bounds on BM25. For another scorer, retain the
    compulsory prefix only and allow all other scores at their worst.
    """
    g=target[:,1].astype('i8');e=target[:,2].astype('i8')
    possible=(e>0)&(g<depth)
    sure=possible&(g+e<=depth)
    assert np.all(~sure|b['valid']) and np.all(~b['valid']|possible)
    if tag=='bm25':
        allowed=possible&((target[:,0]>0) if mask else True)
        return h(g+e)*sure*allowed,h(g+1)*allowed
    fixed=cut[:,0]
    at_risk=(cut.sum(1)>depth)
    inc=b['valid']
    known=inc&(b['positive'] if mask else True)
    mandatory=np.arange(depth)[None,:]<fixed[:,None]
    x=v[tag][:,:depth]
    a=(mandatory&(x>b['x'][:,None])).sum(1)
    # For a compulsory target its own slot is counted by >=.
    z=(mandatory&(x>=b['x'][:,None])).sum(1)
    L=np.where(at_risk,h(z+depth-fixed)*known*sure,b['lo']*known)
    U=np.where(at_risk,np.where(inc,h(a+1)*known,SCALE*possible),b['hi']*known)
    assert (L<=U).all()
    return L,U

def resample(a,seed):
    """Input Q x M x 2. Keep integer contributions up to final division."""
    n=a.shape[0]
    rng=np.random.Generator(np.random.PCG64(seed))
    draws=np.empty((REPS,)+a.shape[1:],dtype='i8')
    for i in range(0,REPS,64):
        count=min(64,REPS-i)
        sel=rng.integers(n,size=(count,n))
        draws[i:i+count]=a[sel].sum(axis=1)
    return draws

def flip(z):return z[...,0]*z[...,1]<0
def forced(lo,hi):return bool((lo[0]>0 and hi[1]<0) or (hi[0]<0 and lo[1]>0))

def audit(folder,task):
    v=load(task,folder)
    rel=v['relevant'];n=len(rel)
    corpus=int(v['corpus'])
    t=(corpus,n,int((rel<0).sum()))
    assert t==((522931,7694,0) if task=='quora' else (DATA[task][1],*DATA[task][3:])),t
    assert not np.any(v['docs']==v['self_id'][:,None])
    assert (np.diff(np.sort(v['docs'],axis=1),axis=1)>0).all()
    assert v['docs'].min()>=0 and v['docs'].max()<corpus
    assert np.all(v['bm25'][:,:-1]>=v['bm25'][:,1:]) and v['bm25'].min()>=0
    for tag in VIEWS:
        x=v[tag]
        assert x.shape==(n,100) and x.dtype==np.float32 and np.isfinite(x).all()
    with np.load(folder/('index_'+task+'.npz'),allow_pickle=False) as f:
        gt,cut=f['truth'],f['cut']
    assert gt.shape==(n,3) and cut.shape==(n,3,2)
    assert (cut[:,:,0]<np.array(DEPTHS)).all() and (cut.sum(2)>=np.array(DEPTHS)).all()
    assert np.array_equal(cut.sum(2)>np.array(DEPTHS),v['boundary'])
    o=[]
    for method in METHODS:
        with np.load(named(task,method,folder),allow_pickle=False) as f:
            o.append(dict(f))
    first,later,other=o
    seed=20261222+TASKS.index(task)
    models=[];pairs=[];pools=[]
    max_drift=''
    if task in DATA:
        with np.load(HERE.parent/('ext_'+task+'.npz'),allow_pickle=False) as f:
            for k in ('relevant','self_id'):assert np.array_equal(v[k],f[k])
            assert np.array_equal(v['docs'][:,:10],f['docs'])
            assert np.array_equal(v['bm25'][:,:10],f['scores'][:,:,1])
            max_drift=np.max(abs(v['mini'][:,:10]-f['scores'][:,:,0]))
    for j,depth in enumerate(DEPTHS):
        docs=v['docs'][:,:depth];hit=(docs==rel[:,None]).any(1)
        common=dict(task=task,n=n,depth=depth,hits=hit.sum())
        pools.append(dict(**common,corpus=corpus,total=10000 if task=='quora' else DATA[task][2],
            absent=(rel<0).sum(),self_exclusions=(v['self_id']>=0).sum(),
            ties=v['boundary'][:,j].sum(),ambiguous_targets=((gt[:,1]<depth)&(gt[:,1]+gt[:,2]>depth)).sum(),
            minilm_max_abs_drift10=max_drift if j==0 else ''))
        low=[];high=[];expanded_l=[];expanded_h=[];record=[];im=[]
        for tag in VIEWS:
            key=f'{depth}_{tag}_'
            x=v[tag][:,:depth]
            b=bounds(x,docs,rel)
            if tag=='bm25':
                assert np.array_equal(b['x'][hit],gt[hit,0])
                assert np.array_equal(b['gt'][hit],gt[hit,1])
            for out in o:
                for typ in ['raw','pos']+(['sigmoid'] if tag in ('mini','tiny') and out is not other else []):
                    assert abs(float(out[key+typ+'_mean'])-out[key+typ].astype('f8').mean())<3e-7
            before=units(first[key+'raw']);after=units(later[key+'raw'])
            assert np.array_equal(before,units(first[key+'pos']))
            assert np.array_equal(before,units(later[key+'pos']))
            assert np.array_equal(before*b['positive'],after)
            assert np.all((before>=b['lo'])&(before<=b['hi']))
            assert np.array_equal(units(other[key+'raw']),b['doc'])
            assert np.array_equal(units(other[key+'pos']),b['doc'])
            im.append(b['doc'])
            observed=np.column_stack((before,after))
            record.append(observed)
            lo=np.column_stack((b['lo'],b['lo']*b['positive']))
            hi=np.column_stack((b['hi'],b['hi']*b['positive']))
            low.append(lo);high.append(hi)
            L,U=zip(*(retrieval_range(v,depth,tag,b,gt,cut[:,j],mask) for mask in (False,True)))
            L=np.column_stack(L);U=np.column_stack(U)
            assert np.all(L<=lo) and np.all(U>=hi),(task,depth,tag)
            expanded_l.append(L);expanded_h.append(U)
            row=dict(**common,model=tag,
                before=float(first[key+'raw_mean']),after=float(later[key+'raw_mean']),
                ordinal=float(later[key+'pos_mean']),ir=float(other[key+'raw_mean']),
                ir_diff_queries=np.count_nonzero(before!=b['doc']),
                exact_before=before.mean()/SCALE,exact_after=after.mean()/SCALE,
                old_lo=lo[:,0].mean()/SCALE,old_hi=hi[:,0].mean()/SCALE,
                new_lo=lo[:,1].mean()/SCALE,new_hi=hi[:,1].mean()/SCALE,
                target_ties=((b['eq']>1)&hit).sum(),nonpositive=(hit&~b['positive']).sum(),
                contributing=(before>0).sum(),changed=(before!=after).sum(),
                lost_strict_first=((b['eq']==1)&(b['gt']==0)&hit&~b['positive']).sum())
            if tag in ('mini','tiny'):
                y=first[key+'input']
                assert np.array_equal(y,later[key+'input'])
                bb=bounds(y,docs,rel)
                s=units(later[key+'sigmoid'])
                assert np.array_equal(units(first[key+'sigmoid']),s)
                assert ((s>=bb['lo'])&(s<=bb['hi'])).all()
                row.update(sigmoid=float(later[key+'sigmoid_mean']),sigmoid_rr_changes=np.count_nonzero(before!=s),
                           **compare_sigmoid(x,y,docs,rel))
            if tag!='bm25':
                st=v[tag+'_stats']
                assert st[:,0].sum()==(100+int(tag=='dual'))*n
                row.update(all_items=st[:,0].sum(),max_tokens=st[:,1].max(),truncated=st[:,2].sum())
            models.append(row)
        arr=np.stack(record,axis=1)
        bootstrap=resample(arr,seed)
        scale=n*SCALE
        for i,k in combinations(range(len(VIEWS)),2):
            delta=record[i]-record[k];s=delta.sum(0)
            z=bootstrap[:,i]-bootstrap[:,k]
            L=(low[i]-high[k]).sum(0);U=(high[i]-low[k]).sum(0)
            wideL=(expanded_l[i]-expanded_h[k]).sum(0)
            wideU=(expanded_h[i]-expanded_l[k]).sum(0)
            assert np.all(L<=s) and np.all(s<=U)
            certain=forced(L,U);large=bool(flip(s) and min(abs(s))*100>=scale)
            left,right=np.quantile(z/scale,[.025,.975],axis=0,method='linear')
            c0,c1=np.quantile((z[:,1]-z[:,0])/scale,[.025,.975],method='linear')
            dcg=(alternative(record[i])-alternative(record[k])).mean(0)
            row=dict(**common,A=VIEWS[i],B=VIEWS[k],primary=(VIEWS[i],VIEWS[k])==PRIMARY and depth==100,
                before=s[0]/scale,after=s[1]/scale,change=(s[1]-s[0])/scale,ir_gap=(im[i]-im[k]).sum()/scale,
                old_lo=L[0]/scale,old_hi=U[0]/scale,new_lo=L[1]/scale,new_hi=U[1]/scale,
                flip=bool(flip(s)),all_orders=certain,margin=large,all_and_margin=certain and large,
                retrieval_forced=forced(wideL,wideU),
                wide_old_lo=wideL[0]/scale,wide_old_hi=wideU[0]/scale,
                wide_new_lo=wideL[1]/scale,wide_new_hi=wideU[1]/scale,
                dcg_before=dcg[0],dcg_after=dcg[1],dcg_flip=bool(flip(dcg)),
                seed=seed,replicates=REPS,old_p025=left[0],old_p975=right[0],
                new_p025=left[1],new_p975=right[1],change_p025=c0,change_p975=c1,
                boot_opposite=forced(left,right),boot_flip=flip(z).sum(),boot_margin=(flip(z)&(np.min(abs(z),axis=1)*100>=scale)).sum())
            pairs.append(row)
            if (VIEWS[i],VIEWS[k])==PRIMARY:
                print(task,depth,'hits',hit.sum(),'delta',np.round(s/scale,6),
                      'ties',certain,'+margin',certain and large,'wide',row['retrieval_forced'],
                      'boot',row['boot_opposite'],'95%',np.round([left,right],5).T.tolist(),'DCG',np.round(dcg,5))
    return pools,models,pairs

def table(file,rows,check):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    if check:
        with file.open(encoding='utf8',newline='') as f:
            reader=csv.DictReader(f)
            assert fields==reader.fieldnames
            for a,b in zip(rows,reader,strict=True):
                for k in fields:
                    v=a.get(k,'')
                    if isinstance(v,(float,np.floating)):assert abs(float(b[k])-v)<5e-12,(k,b[k],v)
                    else:assert str(v)==b[k],(file,k,b[k],v)
    else:
        with file.open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=HERE)
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write',type=Path)
    mode.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.write:a.write.mkdir(parents=True,exist_ok=True)
    groups=[[],[],[]]
    for task in a.tasks:
        for rows,extra in zip(groups,audit(a.folder,task)):rows.extend(extra)
    if a.check:assert tuple(a.tasks)==TASKS
    for rows,name in zip(groups,['pools','models','pairs']):
        table((a.write or a.folder)/('depth_'+name+'.csv'),rows,a.check)
    print('Validated',*[len(g) for g in groups])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main()
