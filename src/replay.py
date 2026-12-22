"""Factor metric, ownership and fanout errors on the entire official test sets."""
from bridge import *
from trace import edges,test,candidates
import csv, time
from batching import intervals, append

def pack(x,k):
    b=len(x)//(k+1)
    assert b*(k+1)==len(x)
    return x[:b],x[b:].reshape(k,b).T

def one(root,name,b=600):
    a=edges(root,name);lo=test(a);neg=candidates(root,name,a)
    x=a[lo:];m=neg.shape[1];tic=time.time()
    ref=Bridge(root,name)
    # Node popularity frozen strictly before the validation period, count incoming events.
    first=np.searchsorted(a[:,0],np.quantile(a[:,0],.70),side='right')
    freq=np.bincount(a[:first,2],minlength=int(a[:,1:3].max())+1)
    pop=np.log1p(freq).astype('f4')
    rng=np.random.default_rng(1516)
    rec=[]
    for ix,(l,r) in enumerate(intervals(int(lo),len(a),b)):
        i=l-lo;j=r-lo
        q=x[i:j];z=neg[i:j]
        # Negative lists from query_batch are row-major. TGB get_all_inds keeps
        # the first floor(L/(k+2)) * (k+2) entries.
        roots=np.concatenate([q[:,1],q[:,2],z.ravel()])
        keep=ref.get_all_inds(len(roots),ref.fixed_k)
        if ix in (0,1) or j==len(x):
            n,t=ref.layout(q,z)
            assert np.array_equal(n,roots[keep])
            # Exercise real head/test on three slices, including the last, and on a full
            # default-sized batch using compact one-channel features.
            sampled=test_stages(root,name,q,z)
            sampled.update(start=l)
            append('head_replay.csv',sampled)
            pred=ref.echo(pop[n]).numpy().ravel()
            assert np.allclose(pred,predict_flat(pop[n],20),atol=1e-5,rtol=0)
        B=len(q);fakeB=len(keep)//22
        jneg=np.arange(B*m)
        same=(jneg//m==jneg%B)
        old_ts=q[jneg//m,0]
        other_ts=q[jneg%B,0]
        layout=dict(data=name,offset=int(l),B=B,m=m,as_B=fakeB,discarded=len(roots)-len(keep),
                    identity_associations=int(same.sum()),same_source=int((q[jneg//m,1]==q[jneg%B,1]).sum()),
                    same_time=int((old_ts==other_ts).sum()),late_time=int((other_ts>old_ts).sum()))
        for method in ['tie','random','train_pop','additive_pop','rare']:
            # Two nontrivial functions: source + 2*destination via the upstream edge
            # predictor configured as an echo, and a frozen destination-only score.
            if method=='tie':
                s=np.zeros(len(roots),'f4')
            elif method=='random':
                s=rng.random(len(roots),dtype='f4')
            elif method=='rare':
                s=pop.max()-pop[roots]
            else:s=pop[roots]
            w=s.copy()
            if method in ('tie','random','train_pop','rare'):
                w[:B]=0 # here a fixed destination-only score at the semantic boundary
            legacy=predict_flat(w[keep],ref.fixed_k)
            repaired_m=predict_flat(w,m)
            p,n_bad=pack(repaired_m,m)
            # Candidate-wise scores are for their own source, not a different row.
            n_good=2*w[2*B:].reshape(B,m)+w[:B,None]
            corr=ref.aligned(p,n_good)
            logits=np.r_[p,n_good.T.ravel()]
            def reducer(v):
                return ref.wrap(torch.from_numpy(v[:,None]))[0]
            native=reducer(legacy)
            raw_head=ref.aligned(*pack(legacy,20))
            m_only=ref.aligned(p,n_bad)
            metric_only=reducer(logits)
            assert .499999<=native<=1.000001
            if method=='tie':
                assert abs(corr-2/(2+m))<1e-6 and abs(native-2/3)<1e-6
            if ix==0 and method=='additive_pop':
                assert abs(native-reducer(pred))<1e-6
            rec.append(dict(**layout,score=method,example=native,fix_reducer=raw_head,
                            plus_size=m_only,correct=corr,only_bad_reducer=metric_only))
        if ix%500==0:print(name,ix,round(time.time()-tic,1))
    v=pd.DataFrame(rec)
    v.to_csv('blocks_'+name+'.csv',index=False)
    for method,g in v.groupby('score',sort=False):
        ans=dict(data=name,queries=int(g.B.sum()),negatives=m,score=method,batches=len(g),
                 nominal_queries=int(g.as_B.sum()),discarded=int(g.discarded.sum()),
                 correct_pair_rate=g.identity_associations.sum()/g.B.sum()/m,
                 same_source_rate=g.same_source.sum()/g.B.sum()/m,
                 same_time_rate=g.same_time.sum()/g.B.sum()/m,later_time_rate=g.late_time.sum()/g.B.sum()/m,
                 example=g.example.mean(),fix_reducer=np.average(g.fix_reducer,weights=g.as_B),
                 plus_size=np.average(g.plus_size,weights=g.B),
                 correct=np.average(g.correct,weights=g.B),only_bad_reducer=g.only_bad_reducer.mean())
        append('stages.csv',ans)
        print(name,method,*[round(ans[k],6) for k in ('example','fix_reducer','plus_size','correct','only_bad_reducer')])

if __name__=='__main__':
    root=Path(sys.argv[1])
    for name in sys.argv[2:]:one(root,name)
