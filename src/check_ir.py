"""Offline NumPy audit from archived inputs, independent of the package replay functions."""
from pathlib import Path
from itertools import combinations
import argparse,csv,math
import numpy as np

FIELDS='first last uniform mteb_old mteb_old_rev mteb_id mteb_id_rev mteb_rename st_bi st_cross tm tm_positive'.split()
BASE=['unigram','bigram','both','BM25']
NEURAL=['mini','tiny','dual']
STEPS=[(3,4),(3,5),(5,7),(8,9),(10,11)]

def table(folder,name,keys,n):
    with (folder/(name+'.csv')).open(newline='',encoding='utf-8-sig') as f:
        a=list(csv.DictReader(f))
    m={tuple(s[k] for k in keys.split()):s for s in a}
    assert n==len(a)==len(m),(name,n,len(a),len(m))
    return m

def same(a,b,tol=2e-12):
    a=np.asarray(a,dtype='f8');b=np.asarray(b,dtype='f8')
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    assert np.max(np.abs(a-b))<=tol,(a,b,np.max(np.abs(a-b)))

def flag(row,key,value):
    assert row[key]==str(bool(value)),(key,row)

def summ(row,f):
    same([row[v] for v in FIELDS],f.mean(axis=0))

def rr(r,k):
    return np.where((k==0)|(r<=k),1./r,0.)

def ranks(x,ptr):
    p=ptr[:-1]
    row=np.repeat(np.arange(len(p)),np.diff(ptr))
    ref=x[p][row]
    first=1+np.add.reduceat((x>ref).astype('i4'),p)
    last=np.add.reduceat((x>=ref).astype('i4'),p)
    peers=(x==ref);peers[p]=False
    return first,last,peers

def score_check(x,ptr,v,k):
    first,last,peers=ranks(x,ptr)
    lo,hi=rr(last,k),rr(first,k)
    h=np.r_[0.,np.cumsum(rr(np.arange(1,int(last.max())+1),k))]
    same(v[:,0],hi);same(v[:,1],lo)
    same(v[:,2],(h[last]-h[first-1])/(last-first+1))
    for j in (3,7):same(v[:,j],hi)
    for j in (4,5,6):same(v[:,j],lo)
    for j in (8,9,11):
        q=v[:,j]
        assert ((q>=lo-1.e-7)&(q<=hi+1.e-7)).all()
        nonzero=q>0
        same(1/np.rint(1/q[nonzero]),q[nonzero],1e-7)
    same(v[:,10],np.where(x[ptr[:-1]]>0,v[:,11],0.))
    return first,last,peers

def paired_check(A,B,ptr,k):
    # Independent oracle. Enumerate every possible common count, including
    # interior values far from any proposed optimal cutoff.
    ar,az,ap=A;br,bz,bp=B
    overlap=np.add.reduceat((ap & bp).astype('i4'),ptr[:-1])
    low=rr(az,k)-rr(br,k);high=rr(ar,k)-rr(bz,k)
    lo=low.copy();hi=high.copy()
    for i in np.flatnonzero(overlap):
        c=overlap[i];u=np.arange(c+1)
        lo[i]=np.min(rr(az[i]-c+u,k)-rr(br[i]+u,k))
        hi[i]=np.max(rr(ar[i]+u,k)-rr(bz[i]-c+u,k))
    assert (lo>=low-1e-12).all() and (hi<=high+1e-12).all()
    def edits(start):
        d=math.fsum(start)
        gain=start-lo if d>0 else hi-start
        # Rational arithmetic in the original. Use a conservative tolerance
        # here and verify both sides of the minimum when checking the records.
        u=np.cumsum(np.sort(gain)[::-1])
        q=np.flatnonzero(u>abs(d)+1.e-10)
        if not len(q):return -1
        i=int(q[0]);assert i==0 or u[i-1]<=abs(d)+1.e-10
        return i+1
    return [np.sum(overlap>0),low.mean(),high.mean(),lo.mean(),hi.mean(),
            edits(rr(ar,k)-rr(br,k)),edits(rr(az,k)-rr(bz,k))]

def check_lexical(folder):
    agg=table(folder,'ir_replay','data model cutoff',16)
    pairs=table(folder,'ir_pairs','data A B cutoff',24)
    steps=table(folder,'ir_interventions','data A B cutoff left right',120)
    cls=table(folder,'ir_class','data model cutoff lift per_compute',160)
    for task,n,m in [('stack',2577,77075),('web',1422,398496)]:
        with np.load(folder/f'ir_{task}.npz',allow_pickle=False) as f:
            x=f['scores'];ptr=f['indptr'].astype('i8');ids=f['ordinal'];scale=f['scale']
        assert x.shape==(m,4) and x.dtype==np.float32 and x.min()>=0 and x.max()<=1
        assert ptr.shape==(n+1,) and ptr[0]==0 and ptr[-1]==m and np.diff(ptr).min()>=2
        assert len(ids)==m and np.all(ids[ptr[:-1]]==0)
        same(np.log2(scale),np.rint(np.log2(scale)))
        for l,h in zip(ptr,ptr[1:]):
            assert np.array_equal(np.sort(ids[l:h]),np.arange(h-l))
        with np.load(folder/f'ir_replay_{task}.npz',allow_pickle=False) as f:
            v=f['out'];assert list(f['fields'])==FIELDS
        assert v.shape==(n,4,2,len(FIELDS)) and np.isfinite(v).all()
        for j,k in enumerate((10,0)):
            run=[];strong=0
            for i,a in enumerate(BASE):
                r=agg[task,a,str(k)];z=v[:,i,j]
                item=score_check(x[:,i],ptr,z,k);run.append(item)
                summ(r,z)
                same([r[u] for u in ['queries','tied','zero_target','zero_changed']],
                     [n,np.sum(item[0]!=item[1]),np.sum(x[ptr[:-1],i]==0),np.sum(z[:,10]!=z[:,11])])
                for lift in ('0','1'):
                    ref=z[:,10+int(lift)].mean()
                    for b in (0,1,8,32,128):
                        t=cls[task,a,str(k),lift,str(b)]
                        same(ref,t['functional'])
                        same([t[u] for u in ['one_state','blocked','updates_only']],[ref]*3,1.e-7)
                        same(t['one_state'],t['updates_only'])
                        same(t['difference'],float(t['blocked'])-float(t['one_state']))
            for a,b in combinations(range(4),2):
                key=task,BASE[a],BASE[b],str(k)
                p=pairs[key];d=v[:,a,j]-v[:,b,j]
                assert int(p['queries'])==n
                summ(p,d)
                y=paired_check(run[a],run[b],ptr,k)
                same([p[u] for u in ['overlap','unrelated_low','unrelated_high','low','high','old_min_edits','new_min_edits']],y)
                flag(p,'unrelated_safe',y[1]>0 or y[2]<0)
                flag(p,'shared_safe',y[3]>0 or y[4]<0)
                for left,right in STEPS:
                    t=steps[key+(FIELDS[left],FIELDS[right])]
                    q,u=d[:,left].mean(),d[:,right].mean()
                    same([t['gap_before'],t['gap_after']],[q,u])
                    flag(t,'flip',q*u<0)
                    robust=q*u<0 and min(abs(q),abs(u))>=.01
                    flag(t,'strong',robust);strong+=int(robust)
            print('Lexical',task,k,n,'verified. Large reversals among 30 contrasts',strong)
    r=pairs['stack','bigram','both','10']
    same([r['mteb_old'],r['mteb_id'],r['tm'],r['tm_positive']],[.032019513,-.060908002,-.060689648,.032019513],1e-9)

def check_modern(folder):
    tags=NEURAL+BASE
    agg=table(folder,'ir_modern','model cutoff',14)
    comparisons=table(folder,'ir_modern_pairs','A B cutoff',30)
    with np.load(folder/'ir_modern.npz',allow_pickle=False) as f:
        assert list(f['fields'])==FIELDS and list(f['names'])==tags
        x=f['scores'];v=f['output'];t=f['totals'];q=f['rr']
    with np.load(folder/'ir_stack.npz',allow_pickle=False) as f:
        ptr=f['indptr'].astype('i8');lex=f['scores']
    n=len(ptr)-1;p=ptr[:-1]
    assert x.shape==(len(lex),len(tags),3) and v.shape==(n,len(tags),2,len(FIELDS))
    assert q.shape==(n,len(tags),2,3) and t.shape==(len(tags),2,3)
    same(t,q.astype('f8').mean(0),1.e-7)
    for i,name in enumerate(tags):
        raw,alt,act=x[:,i,:].T
        if name in NEURAL:
            with np.load(folder/f'ir_neural_{name}.npz',allow_pickle=False) as f:
                same(ptr,f['indptr']);same(raw,f['raw'])
                num,maximum,truncated=f['token_stats']
                assert num==len(lex)+(n if name=='dual' else 0)
                assert truncated==0 and maximum<=(256 if name=='dual' else 512)
            if name=='dual':same(act,(raw+1)*.5)
            else:same(act,1/(1+np.exp(-raw.astype('f8'))),1.5e-7)
        else:
            same(raw,lex[:,BASE.index(name)]);same(act,raw)
        assert alt.min()>0 and alt.max()<=1
        different=target=0
        for l,h in zip(ptr,ptr[1:]):
            ix=np.argsort(raw[l:h],kind='stable')
            def order(a):return np.sign(np.diff(a[l:h][ix]))
            assert np.array_equal(order(raw),order(alt))
            different+=int(not np.array_equal(order(raw),order(act)))
            target+=int(not np.array_equal(np.sign(raw[l:h]-raw[l]),np.sign(act[l:h]-act[l])))
        mask=raw[p]<=0
        for j,k in enumerate((10,0)):
            z=v[:,i,j];r=agg[name,str(k)]
            assert int(r['queries'])==n
            first,last,_=score_check(raw,ptr,z,k)
            summ(r,z)
            same([r['tied'],r['nonpositive'],r['masked_contributions'],r['activated_reorders'],r['activated_target_reorders']],
                 [np.sum(first!=last),mask.sum(),np.sum(q[:,i,j,0]!=q[:,i,j,1]),different,target])
            same([r['raw'],r['positive'],r['activated']],t[i,j])
            same(r['mask_loss'],t[i,j,1]-t[i,j,0])
            same(q[:,i,j,0],np.where(mask,0.,q[:,i,j,1]))
            same(q[:,i,j,0:2],z[:,-2:],1.e-7)
            a,b,_=ranks(act,ptr)
            lo=rr(b,k)*(act[p]>0);hi=rr(a,k)*(act[p]>0)
            assert ((q[:,i,j,2]>=lo-1.e-7)&(q[:,i,j,2]<=hi+1.e-7)).all()
    for i,h in combinations(range(len(tags)),2):
        if i>=3:continue
        for j,k in enumerate((10,0)):
            w=comparisons[tags[i],tags[h],str(k)]
            summ(w,v[:,i,j]-v[:,h,j])
            a,b,c=t[i,j]-t[h,j]
            same([w['raw'],w['positive'],w['activated']],[a,b,c])
            for key,u in [('',b),('natural_',c)]:
                flag(w,key+'flip',a*u<0)
                flag(w,key+'strong',a*u<0 and min(abs(a),abs(u))>=.01)
    print('Neural and lexical control checks passed on',n,'lists. MRR@10 contrasts with opposite margins of at least .01',
          [(a,b) for (a,b,k),w in comparisons.items() if k=='10' and w['strong']=='True'])

def check_versions(folder):
    with np.load(folder/'ir_stack.npz',allow_pickle=False) as f:ptr=f['indptr'].astype('i8')
    with np.load(folder/'ir_modern.npz',allow_pickle=False) as f:
        x=f['scores'][:,:,0];tags=list(f['names']);logged=f['rr'];ref=f['totals']
    trials=table(folder,'ir_versions','model cutoff',14)
    pairs=table(folder,'ir_version_pairs','A B cutoff',42)
    valid=x[ptr[:-1]]>0
    arr=[]
    for w,ver in enumerate(('173','174')):
        with np.load(folder/f'ir_tm{ver}.npz',allow_pickle=False) as f:
            u=f['rr'];assert list(f['names'])==tags
            same(f['totals'],ref[:,:,1-w])
            same(u,logged[:,:,:,1-w])
            arr.append(u.astype('f8'))
    same(arr[1],arr[0]*valid[:,:,None])
    first,last,_=ranks(x,ptr)
    for j,k in enumerate((10,0)):
        lo,hi=rr(last,k),rr(first,k)
        lower=np.stack([lo.mean(0),(lo*valid).mean(0)])
        upper=np.stack([hi.mean(0),(hi*valid).mean(0)])
        robust=[]
        for i,name in enumerate(tags):
            r=trials[name,str(k)]
            same([r[t] for t in ['before','after','latest','before_lo','before_hi','after_lo','after_hi',
                                   'changed','removed_unique_first']],
                 [ref[i,j,1],ref[i,j,0],ref[i,j,0],lower[0,i],upper[0,i],lower[1,i],upper[1,i],
                  np.sum(arr[0][:,i,j]!=arr[1][:,i,j]),np.sum((last[:,i]==1)&~valid[:,i])])
        for i,h in combinations(range(len(tags)),2):
            p=pairs[tags[i],tags[h],str(k)]
            small=lower[:,i]-upper[:,h];big=upper[:,i]-lower[:,h]
            unique=(first[:,i]==last[:,i])&(first[:,h]==last[:,h])
            a,b=ref[i,j,[1,0]]-ref[h,j,[1,0]]
            same([p[t] for t in ['before','after','before_lo','before_hi','after_lo','after_hi',
                                'no_target_ties','unique_before','unique_after']],
                 [a,b,small[0],big[0],small[1],big[1],unique.sum(),
                  *[(v[unique,i,j]-v[unique,h,j]).mean() for v in arr]])
            flag(p,'strong',a*b<0 and min(abs(a),abs(b))>=.01)
            clear=bool((small[0]>0 and big[1]<0) or (big[0]<0 and small[1]>0))
            flag(p,'flips_all_tie_rules',clear)
            if clear:robust.append((str(tags[i]),str(tags[h])))
        print('Adjacent releases',k,'forced reversals under all tie orders',robust)

def check_probe(folder):
    tbl=table(folder,'ir_probes','evaluator',5)
    for key in ['mteb-2.18.7','mteb-2.28.13','torchmetrics-1.7.3','torchmetrics-1.7.4','torchmetrics-1.9.0']:
        row=tbl[key,]
        id_order=key=='mteb-2.28.13'
        mask=key in ['torchmetrics-1.7.4','torchmetrics-1.9.0']
        same([row[k] for k in 'negative_top zero_top positive_top ties_first ties_last ties_renamed'.split()],
             [int(not mask),int(not mask),1,1/3 if id_order else 1,1/3,1],2e-8)
        flag(row,'sign_sensitive',mask);flag(row,'id_sensitive',id_order)
        flag(row,'input_order_sensitive',not id_order)
    print('Six diagnostic calls verified on five metric versions')

def run(folder,lexical_only=False):
    check_lexical(folder)
    check_probe(folder)
    if not lexical_only:
        check_modern(folder)
        check_versions(folder)

def main():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',default=Path(__file__).resolve().parent,type=Path)
    p.add_argument('--lexical-only',action='store_true')
    a=p.parse_args()
    run(a.folder,a.lexical_only)
if __name__=='__main__':main()
