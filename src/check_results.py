"""Offline integrity and sign checks. Requires numpy, no torch, network or model files.
A recorded run is not a proof of external incidence, scientific priority or acceptance.
"""
import sys,csv,math
from pathlib import Path
from fractions import Fraction
import numpy as np

def read(d,name):
    with (d/name).open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))

def get(rows,**kv):
    z=[r for r in rows if all(r[k]==str(v) for k,v in kv.items())]
    assert len(z)==1,(kv,len(z))
    return z[0]

def col(rows,key,kind=float):return np.array([kind(t[key]) for t in rows])
def same(a,b,eps=1e-8):
    assert np.isfinite(np.asarray(a)).all()
    np.testing.assert_allclose(a,b,atol=eps,rtol=0)

def math_report(d):
    count=0
    for f,n in [('local_bound.csv',43602),('pair_local.csv',171227)]:
        z=read(d,f)
        assert not any(col(z,'violations',int))
        assert col(z,'pools' if 'pair' in f else 'units',int).sum()==n
    proto=read(d,'robust_verify.csv')
    assert sum(col(proto,'systems',int))==136705*3
    assert max(Fraction(x['worst_one_round']) for x in proto)==Fraction(1,2)
    assert not any(col(proto,'violations',int))
    z=read(d,'exact_checks.csv')
    total=sum(int(t['instances']) for t in z if t['case']=='two_units')
    assert total==3636192 and not any(int(t['misclassified'] or 0) for t in z)
    z=read(d,'exact_matrix.csv')
    assert sum(col(z,'histograms',int))==125476 and not any(col(z,'incorrect',int))
    for x in read(d,'pair_mixtures.csv'):
        assert float(x['tri_score_max'])<=float(x['upper'])+1e-14
    for x in read(d,'mixtures.csv'):
        assert float(x['max_over_ternary'])<=float(x['general'])+1e-14
    print('Proof checks: 171227 pair pools, 136705 small systems x 3 tolerances,',total,'two-unit circuits')

def audit_report(d):
    z=read(d,'pooled.csv')
    good=[r for r in z if r['path']=='repaired']
    assert len(good)==6
    for r in good:
        assert r['exact_wiring']=='True'
        assert float(r['observed_max'])<=float(r['eps'])
        for k in ('order_ratio','column_ratio','split_ratio','row_ratio'):
            assert 0<=float(r[k])<1
    for r in z:
        if r['path']!='repaired':assert float(r['witness'])>.1
    ss=read(d,'robust_bench.csv')
    for tag in ('repaired','fp64-ref','v080','example-reduction'):
        grp=[t for t in ss if t['path']==tag]
        assert len(grp)==6 and all((r['passed']=='True')==(tag in ('repaired','fp64-ref')) for r in grp)
    for x in read(d,'endpoints.csv'):
        assert abs(float(x['target'])-float(x['source']))-float(Fraction(x['exact']))<=2e-6
        assert float(x['witness_discrepancy'])<2e-6
    q=read(d,'cross.csv')
    for name in ('drug','nbf','ultra'):
        x=get(q,implementation=name,variant='unfiltered',probe='strict_win')
        a=get(q,implementation=name,variant='filtered-target-only',probe='strict_win')
        assert float(x['value'])==.5 and float(a['value'])==1
    print('Live-source result files: 6 repaired shapes passed, 6 historical collapses and 6 broadcasts witnessed')
    for s,r in [('uniform_scores',763),('random_sparse',763),('bounded',763),('code50',50),('code50_permuted',50)]:
        v=get(read(d,'resolution.csv'),strategy=s,calls=r,mutation='one_replacement')
        assert float(v['clean_max_abs'])<float(v['tolerance'])
        print(s,v['calls'],'calls',v['detected'],'/',v['trials'],'one-replacement checks')

def graph(d,tag,n,m,batches):
    print(tag,n,'queries,',m,'negatives each')
    recent=[x for x in read(d,'baselines_'+tag+'.csv') if x['score']=='recency_online']
    sizes=col(recent,'n',int);starts=col(recent,'start',int)
    assert len(recent)==batches and sizes.sum()==n and (np.diff(starts)==sizes[:-1]).all()
    assert max(abs(col(recent,'correct')-col(recent,'f64')))<5e-7
    assert max(abs(col(recent,'only_bad_reducer')-col(recent,'broadcast_f64')))<2e-6
    w=sizes/n
    final=read(d,'sthn.csv')
    cap=get(read(d,'collision_caps.csv'),data=tag,protocol='strict-past')
    coords=[]
    for seed in (123,124,125):
        s=get(final,name=tag,seed=seed,epochs=2,skip=0)
        y=read(d,f'sthn_{tag}_{seed}_2_0_0.csv')
        assert np.array_equal(col(y,'start',int),starts) and np.array_equal(col(y,'n',int),sizes)
        assert np.all(col(y,'mrr')<=col(y,'cap')+1e-6)
        assert sum(col(y,'forced_ties',int))==int(cap['forced_ties'])
        same(w@col(y,'cap'),float(cap['max_deterministic']))
        same(w@col(y,'mrr'),float(s['correct']))
        same(w@col(y,'example_reducer'),float(s['example_weighted']))
        same(col(y,'example_reducer').mean(),float(s['example_reducer']))
        gap=np.array([col(y,'mrr')-col(recent,'correct'),col(y,'example_reducer')-col(recent,'only_bad_reducer')])
        coords.append(gap)
        print('  seed',seed,'correct/public gap',np.round(gap@w,7))
    y=np.stack(coords)
    avg=y.mean(0)@w
    gap=get(read(d,'gaps.csv'),data=tag,A='STHN_avg',B='recency_online')
    same(avg,[float(gap['correct']),float(gap['public'])])
    print('  reversal for each of the three seeds:',bool(((y[:,0]@w<0)&(y[:,1]@w>0)).all()))
    asm=read(d,'full_assembly_'+tag+'.csv')
    assert len(asm)==batches and np.array_equal(col(asm,'start',int),starts)
    for row in read(d,'assembly_'+tag+'.csv'):
        a=asm[int(row['batch'])]
        for k in ('public_STHN','public_recency'):same(float(row[k]),float(a[k]),2e-7)
    for stage in ['public','reducer','correct']:
        diff=col(asm,stage+'_STHN')-col(asm,stage+'_recency')
        for agg,f in [('per_batch',diff.mean()),('per_query',diff@w)]:
            entry=get(read(d,'assembly_summary.csv'),data=tag,coverage='full',stage=stage,aggregation=agg)
            same(float(entry['gap']),f)
        print('  seed 123,',stage,'equal-batch and query-weighted gaps',np.round([diff.mean(),diff@w],7))
    shapes={int(r['B']) for r in read(d,'inputs.csv') if r['data']==tag and r['proper_slots']=='True'}
    assert set(sizes)==shapes

def kg(d):
    a=read(d,'kg.csv');values=[]
    for s in (51,52,53):
        entry=get(a,model='distmult',seed=s,direction='both',subgroup='all')
        r=np.load(d/f'kg_distmult_{s}.npz')['ranks'].reshape(-1,3)
        assert r.shape==(40932,3)
        raw=r[:,0];filt=r[:,1]
        assert min(raw)>=1 and (filt<=raw).all() and (filt>0).all()
        assert (raw==1).sum()==int(entry['raw_rank_one'])
        v=np.array([np.mean(1./(raw+1)),np.mean(1./raw),np.mean(1./filt)])
        same(v,[float(entry[k]) for k in ('unfiltered_public','raw_correct','filtered_public')])
        values.append(v)
    p=read(d,'padding.csv')
    assert all(abs(float(r['delta']))<=float(r['worst'])+1e-12 for r in p)
    assert all(abs(float(r['witness'])-float(r['worst']))<1e-12 for r in p)
    print('FB15k-237 mean public-raw / corrected-raw / filtered',np.mean(values,axis=0).round(7))
def linked(d,filename='linked.csv'):
    """Reconstruct the public head witness using only the two block lengths."""
    data=read(d,filename)
    refs=['06b665887fd6b11d2a15835203ecaba81819d53a','cb952d7f3173b3214dc6435b570b232de6c8c91b']
    assert len(data)==60
    for rev in refs:
        for B,m in ((11,20),(11,41),(11,42),(11,1000),(600,1000)):
            b,drop=divmod(B*(m+2),22)
            for head in ('destination','sum'):
                for label,t in [('loss',0),('tie',1),('win',2)]:
                    r=get(data,revision=rev,B=B,m=m,head=head,pattern=label)
                    assert (int(r['script_width']),int(r['apparent']),int(r['dropped']))==(20,b,drop)
                    assert r['excluded']==str(b>=2*B)
                    # h true targets remain at the start of the destination block.
                    # The other B-h occur once per destination block as sources.
                    h=max(0,2*B-b)
                    n=(h+(B-h)*21*(head=='sum')) if t!=1 else 0
                    assert int(r['changed_logits'])==n
                    def value(N,changed,first_changed):
                        if not changed or t==1:return 2/3
                        different=N-changed if first_changed else changed
                        wins=(t==2)==bool(first_changed)
                        return 2/3+(different/(N-1))*(1/3 if wins else -1/6)
                    for key,z in [('script',value(21*b,n,h)),
                                  ('width_corrected',value((m+1)*B,B,True)),
                                  ('aligned',[1/(m+1),2/(m+2),1][t])]:
                        assert abs(float(r[key])-z)<5e-7,(key,B,m,t)
    print(filename,'two revisions, 60 controlled cases, 180 aggregate values verified')
    return data

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O to keep assertions')
    import argparse
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('folder',nargs='?',default=Path(__file__).resolve().parent,type=Path)
    arg.add_argument('--recorded',action='store_true',help='also require the archived, hardware-specific observations and six weight files')
    args=arg.parse_args()
    d=args.folder.resolve()
    math_report(d);audit_report(d)
    for task in [('software',223471,1000,374),('github',2624932,20,4375)]:graph(d,*task)
    kg(d)
    from check_extended import check
    check(d,args.recorded)
    if args.recorded or (d/'linked.csv').exists():
        first=linked(d)
        if args.recorded or (d/'linked_legacy_env.csv').exists():
            second=linked(d,'linked_legacy_env.csv')
            for key,count in [('script',24),('width_corrected',16),('aligned',0)]:
                drift=[abs(float(a[key])-float(b[key])) for a,b in zip(first,second)]
                assert sum(v!=0 for v in drift)==count and max(drift)<=2**-22
    if args.recorded or (d/'ir_modern.npz').exists():
        from check_ir import run
        run(d)
    if args.recorded or (d/'external.csv').exists():
        import check_external
        check_external.check(d)
        check_external.check_extras(d,d if (d/'ir_tm173.npz').exists() else Path(__file__).resolve().parent,args.recorded)
    print('Evidence checked. This command does not retrain a model.')
