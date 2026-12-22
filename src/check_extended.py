"""Independent NumPy checks for the decision, version and role experiments.
Recompute from per-batch traces, never edit input files. No network, torch or pandas.
--recorded also checks the original machine-specific observations used by the manuscript.
"""
import csv
import hashlib
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from check_results import read,get,col,same
from stage import infer
import batch_stage

TAGS=('software','github')
SEEDS=(123,124,125)
def flag(b):
    return {'True':True,'False':False}[b]

def axis(a,start,n):
    np.testing.assert_array_equal(col(a,'start',int),start)
    np.testing.assert_array_equal(col(a,'n',int),n)

def probes(d,strict):
    a=read(d,'simple.csv')
    assert len(a)==36 and all((x['smoke']=='pass')==(x['robust']=='pass') for x in a)
    num=sum(x['smoke']!='pass' for x in a)
    if strict:assert num==13
    t=read(d,'simple_weights.csv')
    assert len(t)==128 and not any(flag(x['detected']) for x in t if x['check']=='smoke')
    checks=[s for s in t if s['check']=='weight-witness']
    if strict:
        assert not any(flag(x['detected']) for x in t if x['variant']=='github' and x['check']!='weight-witness')
        assert sum(flag(x['detected']) for x in checks)==6
    u=read(d,'resolution.csv')
    if strict:
        counts={'bounded':(2048,2048),'random_half':(0,0),'random_sparse':(2048,2048),
                'code50':(2048,0),'code50_permuted':(2048,2048),'uniform_scores':(1861,2029)}
        for strategy,ns in counts.items():
            for mut,n in zip(('one_replacement','opposite_two_rows'),ns):
                r=get(u,strategy=strategy,mutation=mut,calls=50 if strategy.startswith('code') else 763)
                assert int(r['detected'])==n and int(r['trials'])==2048
    print('Simple vs randomized:',num,'nonpasses of 36. Smoke-only weight failures: 0.')

def decision(d,strict):
    scores={}
    for r in read(d,'scores.csv'):
        scores[r['data'],r['predictor']]=[float(r[k]) for k in ('correct_equal_batches','correct')]
    for tag in TAGS:
        a=read(d,f'public_edgebank_{tag}.csv')
        y=col(a,'mrr')
        scores[tag,'EdgeBank']=[y.mean(),np.average(y,weights=col(a,'n',int))]
    for r in read(d,'padding.csv'):
        scores[r['world'],r['seed']]=[float(r[k]) for k in ('replicas','once')]
    pairs=read(d,'weight_pairs.csv')
    s=read(d,'weight_cert.csv')
    assert len(pairs)==150 and len(s)==8
    assert sum(map(int,col(s,'pairs',int)))==len(pairs)
    trusted=0
    for t in s:
        g=t['variant']
        a=[p for p in pairs if p['variant']==g]
        assert len(a)==int(t['pairs'])
        keys={x[k] for x in a for k in ('left','right')}
        assert {tuple(sorted((p['left'],p['right']))) for p in a}==set(combinations(sorted(keys),2))
        assert int(t['calls'])+1==int(t['groups'])
        assert float(t['lower'])<=float(t['true_worst'])+1e-12<=float(t['upper'])+2e-12
        assert float(t['gap_bound'])+1e-12>=float(t['true_gap'])
        assert flag(t['detects'])==(float(t['lower'])>0)
        safe=0
        for p in a:
            x,y=np.subtract(scores[g,p['left']],scores[g,p['right']])
            same([x,y,abs(x-y)],[float(p[k]) for k in ('observed_gap','correct_gap','abs_gap_error')],2e-10)
            b=abs(x)>float(t['gap_bound'])+2*float(t['eps'])
            assert flag(p['certified'])==b and flag(p['undecided'])!=b
            assert flag(p['flip'])==(x*y<0)
            assert abs(x-y)<=float(t['true_gap'])+1e-12 and (not b or x*y>0)
            safe+=int(b)
        assert safe==int(t['certified'])
        trusted+=safe
    if strict:
        assert trusted==144 and not any(flag(p['flip']) for p in pairs)
        assert sum(flag(p['detects']) for p in s)==6
    print('Weighting:',trusted,'of 150 certified. Empirical sign changes:',sum(flag(p['flip']) for p in pairs))
    u=read(d,'batch_decisions.csv')
    assert len(u)==110
    safe=[0,0]
    for tag in TAGS:
        a=[p for p in u if p['data']==tag]
        names={p[k] for p in a for k in ('A','B')}
        assert len(a)==55 and len(names)==11 and 'EdgeBank' not in names
        assert {tuple(sorted((p['A'],p['B']))) for p in a}==set(combinations(sorted(names),2))
        for p in a:
            x=scores[tag,p['A']][1]-scores[tag,p['B']][1]
            same(x,float(p['gap']),2e-10)
            for i,kind in enumerate(('unknown_K','equal_K')):
                b=abs(x)>float(p[kind+'_threshold'])
                assert b==flag(p[kind+'_safe'])
                safe[i]+=int(b)
    if strict:assert safe==[98,110]
    print('Batch checks, unknown pools vs length bound:',safe,'of 110.')

def coverage(d):
    hist=read(d,'role_hist.csv')
    z=read(d,'thgl_coverage.csv')
    assert len(z)==4 and col(z,'queries',int).sum()==14456971
    assert not any(col(z,'targets_in_negatives',int))
    caps=read(d,'role_caps.csv')
    check={}
    for row in z:
        name=row['data']
        h={int(x['k']):int(x['queries']) for x in hist if x['data']==name}
        assert sum(h.values())==int(row['queries'])
        assert set(h)==set(range(1,int(row['m'])+2)) and min(h.values())>=0
        assert sum(h.values())-h[1]==int(row['queries_forced_tied'])
        r=infer(h,0,0)
        ref=get(caps,data=name)
        same(float(r.ceiling),float(ref['tie_ceiling']),1e-12)
        same(float(r.exchange_ceiling),float(ref['exchange_ceiling']),1e-12)
        same(float(r.ceiling),float(row['cap']),1e-12)
        e=float(row['edge']);g=float(row['guard'])
        assert flag(row['guaranteed'])==(float(r.ceiling)+g<e<.5-g)
        assert flag(ref['forces_in_expectation'])==(float(r.exchange_ceiling)+g<e<.5-g)
        if name in TAGS:
            bounds=read(d,'boundary.csv')
            for feature in ['outgoing','plus_type']:
                x=get(bounds,data=name,features=feature)
                same(float(x['upper']),float(r.ceiling),1e-12)
                assert flag(x['forced_reversal'])
            assert not flag(get(bounds,data=name,features='plus_type_and_indegree')['forced_reversal'])
        check[name]=h
    print('All four THGL tasks covered. Verified both ceilings for all 14,456,971 occurrences.')
    return check

def version(d,strict):
    totals=np.zeros(3,dtype=int)
    for name in TAGS:
        z=read(d,'history_'+name+'.csv')
        t=get(read(d,'history_summary.csv'),data=name)
        start,n=col(z,'start',int),col(z,'n',int)
        assert n.sum()==int(t['queries']) and flag(t['caller_identical'])
        assert all(np.diff(start)==n[:-1])
        means=[np.average(col(z,k),weights=n) for k in ['old','current']]
        same(means,[float(t['before200']),float(t['current'])],1e-12)
        same(means[0],float(t['old_run']),2e-7)
        e=get(read(d,'edge_verify.csv'),data=name)
        same(means[1],float(e['reference']),1e-12)
        assert float(e['max_abs_block_after_cast'])==0
        for a,b in [('early','same_time_first'),('late','delayed'),('changed','changed'),
                    ('increased','improved'),('decreased','worsened'),('any_window_change','any_changed')]:
            assert col(z,a,int).sum()==int(t[b])
        assert int(t['changed'])==int(t['improved'])+int(t['worsened'])
        if strict:
            assert int(t['changed'])==dict(software=10192,github=203090)[name]
            assert round(means[0],3)==dict(software=.449,github=.413)[name]
        for seed in SEEDS:
            a=read(d,'full_assembly_'+name+('' if seed==123 else f'_{seed}')+'.csv')
            axis(a,start,n)
            assert np.all(col(a,'effective_m',int)==20)
            assert np.all(col(a,'effective_B',int)==(n*(col(a,'m',int)+2))//22)
            b=get(read(d,'assembly_seeds.csv'),name=name,seed=seed)
            public,rec=[col(a,k).mean() for k in ['public_STHN','public_recency']]
            aligned,correct=[np.average(col(a,k),weights=n) for k in ['correct_STHN','correct_recency']]
            same([public,rec,aligned,aligned-correct],[float(b[k]) for k in
                ('public','shared_public_recency','checked','shared_checked_gap')],2e-9)
            totals+=[int((public-e)*(aligned-e)<0) for e in means]+[int((public-rec)*(aligned-correct)<0)]
    if strict:np.testing.assert_array_equal(totals,[3,6,1])
    print('Reversals out of six. Earlier memory / later memory / shared replay:',totals.tolist())

def by_key(a,key):
    out=defaultdict(list)
    for r in a:out[r['mode'],int(r[key])].append(r)
    return out

def sweep(d,h,strict):
    batches=read(d,'batch_stage.csv')
    stages=read(d,'stage_summary.csv')
    shape=read(d,'shapes_summary.csv')
    role=read(d,'roles_summary.csv')
    shuffle=read(d,'shuffle_summary.csv')
    equal=read(d,'equal_summary.csv')
    assert list(map(len,[batches,stages,shape,role,shuffle,equal]))==[12,12,48,24,30,24]
    codes=[('split',32),('split',48),('split',128),('split',600),('swap',48),('swap',600),('joint',48),('joint',600)]
    restore=Path.cwd()
    try:
        os.chdir(d)
        truth=batch_stage.compute(write=False)
    finally:os.chdir(restore)
    for row in truth:
        a=get(batches,data=row['data'],contract=row['contract'],seed=row['seed'])
        assert all(a[k]==str(v) for k,v in row.items())
    for tag in TAGS:
        with np.load(d/f'group_sizes_{tag}.npz',allow_pickle=False) as f:
            mat=f['queries'].astype('int64')
        n=mat.sum(1)
        ix=mat[:,-1]>0
        assert mat[ix,-1].sum()==(607126 if tag=='github' else 0)
        k=np.arange(mat.shape[1])
        tied=mat[:,1:]@(k[1:]-1)
        expected=(mat[:,1:]@(2./(k[1:]+1)))/n
        perm=(mat[:,1:]@(np.cumsum(1./k[1:])/k[1:]))/n
        rad={int(z['B']):z for z in read(d,'pooled.csv') if z['path']=='repaired' and z['data']==tag}
        def avg(a,key):return float(np.average(col(a,key),weights=n))
        def tot(a,key):return int(col(a,key,int).sum())
        for seed in SEEDS:
            base=read(d,f'native_{tag}_{seed}.csv')
            start=col(base,'start',int)
            axis(base,start,n)
            np.testing.assert_array_equal(tied,col(base,'empty_pairs',int))
            same(expected,col(base,'cap'),1e-12)
            assert np.all(col(base,'retie_empty')<=expected+1e-12)
            assert np.array_equal(tied,sum(col(base,j,int) for j in ['equal','neg_higher','neg_lower']))
            assert np.all(col(base,'broken_rows',int)>=col(base,'rows_over_local_cap',int))
            for contract in ('unknown','equal'):
                a=get(stages,data=tag,seed=seed,contract=contract)
                b=get(batches,data=tag,seed=seed,contract=contract)
                error=[float(rad[m]['gamma']) if contract=='equal' else
                       float(rad[m]['radius'])+float(rad[m]['eps']) for m in n]
                eta=float(np.average(error,weights=n))+1e-11
                y=avg(base,'aligned')
                same([eta,y],[float(a['eta']),float(a['scalar'])],1e-14)
                inf=infer(h[tag],y,eta)
                assert inf.min_queries==int(a['lower_count'])==int(b['global_lower'])
                assert inf.min_queries<=int(b['batch_lower'])<=int(b['direct'])==int(a['direct_count'])
                assert int(a['direct_count'])==tot(base,'rows_over_local_cap')
                assert float(inf.min_advantage)<=float(a['observed_advantage'])+1e-12
                fam=contract+'_K'
                same([float(r[fam+'_threshold']) for r in read(d,'batch_decisions.csv')
                      if r['data']==tag],2*eta,2e-14)
            raw=by_key(read(d,f'shapes_{tag}_{seed}.csv'),'chunk')
            assert sorted(raw)==sorted(codes)
            for (mode,size),a in raw.items():
                axis(a,start,n)
                summary=get(shape,name=tag,seed=seed,mode=mode,chunk=size)
                np.testing.assert_array_equal(col(a,'empty_pairs',int),tied)
                same([avg(a,'aligned'),avg(a,'retie_empty'),max(col(a,'max_abs'))],
                     [float(summary[j]) for j in ('mrr','retie','max_abs')],1e-12)
                assert np.all(col(a,'retie_empty')<=expected+1e-12)
                for k0,k1 in [('broken_rows','broken_queries'),('over_cap','violated_query_caps'),
                              ('rank_changed','rank_changed'),('score_changed','logit_changed')]:
                    assert tot(a,k0)==int(summary[k1])
                if mode=='split' and size==48:
                    same(col(a,'aligned'),col(base,'ref'),1e-12)
                    assert np.array_equal(col(a,'broken_rows',int),col(base,'broken_rows',int))
                if strict:
                    assert max(col(a,'max_abs'))<2e-4
                    if mode=='joint':assert tot(a,'broken_rows')==0
            rr=by_key(read(d,f'roles_{tag}_{seed}.csv'),'chunk')
            assert len(rr)==4
            for (mode,size),a in rr.items():
                axis(a,start,n)
                t=get(role,data=tag,seed=seed,mode=mode,chunk=size)
                same(col(a,'fixed'),col(raw[mode,size],'aligned'),2e-12)
                same(col(a,'ceiling'),perm,2e-12)
                assert np.all(col(a,'uniform')<=perm+2e-12)
                assert np.all(col(a,'minimum')<=col(a,'uniform')+2e-12)
                assert np.all(col(a,'maximum')>=col(a,'uniform')-2e-12)
                assert tot(a,'changed')==tot(raw[mode,size],'broken_rows')
                for key in ['fixed','uniform','minimum','maximum','ceiling']:
                    same(avg(a,key),float(t[key]),2e-12)
            controls=by_key(read(d,f'shuffle_{tag}_{seed}.csv'),'shuffle_seed')
            assert len(controls)==5
            for (mode,j),a in controls.items():
                axis(a,start,n)
                t=get(shuffle,data=tag,seed=seed,mode=mode,shuffle_seed=j)
                same(col(a,'raw'),col(base,'ref'),1e-12)
                same(avg(a,'mrr'),float(t['mrr']),2e-12)
                if strict:assert max(col(a,'max_abs'))<2e-4
            if tag=='github':
                eq=by_key(read(d,f'equal_github_{seed}.csv'),'chunk')
                assert sorted(eq)==sorted(codes)
                for (mode,size),a in eq.items():
                    axis(a,start[ix],mat[ix,-1])
                    t=get(equal,data=tag,seed=seed,mode=mode,chunk=size)
                    same(col(a,'rr_sum').sum()/607126,float(t['mrr']),2e-12)
                    for k0 in ['first','last','unequal']:assert tot(a,k0)==int(t[k0])
                    if not int(t['unequal']):
                        same(float(t['mrr']),1/11,2e-12)
                        assert int(t['first'])==int(t['last'])==0
            print(tag,seed,'aggregate / batch lower bound / direct count',
                  [int(b[k0]) for k0 in ('global_lower','batch_lower','direct')])
    if strict:
        for tag,seed,v in [('software',123,(61857,62042,131202)),('software',124,(0,3,16418)),
                            ('software',125,(0,0,5675)),('github',123,(0,7,32079)),
                            ('github',124,(0,1522,108568)),('github',125,(240576,242761,422290))]:
            t=get(batches,data=tag,seed=seed,contract='equal')
            assert tuple(int(t[k]) for k in ('global_lower','batch_lower','direct'))==v
        for s in (d/'weights.sha256').read_text().splitlines():
            digest,file=s.split()
            assert hashlib.sha256((d/file).read_bytes()).hexdigest()==digest
            with np.load(d/file,allow_pickle=False) as f:
                assert sum(f[k].size for k in f.files)==173352
        from witness import run
        records=run(d,[])
        stored=read(d,'witness.csv')
        assert len(stored)==39
        for t in records:
            a=get(stored,device='recorded',seed=t['seed'])
            for k in ['target','opponent_min','opponent_max','span','rr']:
                same(t[k],float(a[k]),2e-15)
    print('All aggregate counts, eight head configurations, role averages and shuffle controls checked.')

def support(d,sampler=False):
    from fractions import Fraction as Q
    key='support_sampler' if sampler else 'support'
    inputs=read(d,key+'.csv');classes=read(d,key+'_hist.csv')
    coverage=read(d,'thgl_coverage.csv');past=read(d,'history_summary.csv')
    assert len(inputs)==4
    for row in inputs:
        name=row['data'];base=get(coverage,data=name)
        for key in ('nodes','queries','m'):assert base[key]==row[key]
        n=int(row['queries']);m=int(row['m'])
        bucket=[a for a in classes if a['data']==name]
        assert np.array_equal(col(bucket,'k',int),np.arange(1,m+2))
        counts=list(map(int,col(bucket,'queries',int)))
        assert sum(counts)==n and min(counts)>=0
        assert sum(counts[1:])==int(row['queries_with_peers'])
        assert sum(j*c for j,c in enumerate(counts))==int(row['peers'])
        if sampler:
            original=get(read(d,'support.csv'),data=name)
            assert int(row['queries_with_peers'])<=int(row['le_one_target'])<=n
            assert int(original['never_source_nodes'])<=int(row['le_one_nodes'])<=int(base['nodes'])
            assert int(original['never_source_target'])<=int(row['le_one_target'])
        else:assert int(row['queries_with_peers'])<=int(row['never_source_target'])<=int(base['empty_positive'])
        tie=sum(Q(c*2,k+1) for k,c in enumerate(counts,1))/n
        harmonic=Q();perm=Q()
        for k,c in enumerate(counts,1):
            harmonic+=Q(1,k)
            perm+=c*harmonic/k
        perm/=n
        same([float(row['tie_ceiling']),float(row['exchange_ceiling'])],[float(tie),float(perm)],2.e-12)
        assert perm>=tie
        if sampler:assert float(tie)<=float(original['tie_ceiling'])+1.e-12
        else:assert float(tie)+1.e-12>=float(base['cap'])
        forced=lambda a,b:a+Q(1,10000)<b<Q(4999,10000)
        for width,field in ((tie,'forced'),(perm,'forced_in_expectation')):
            assert forced(width,Q(base['edge']))==flag(row[field])
            same(float(row['reference']),float(base['edge']))
        if name in TAGS:
            old=get(past,data=name)['before200']
            assert int(row['different_type'])==0
            same(float(row['before200']),float(old))
            assert forced(tie,Q(old))==flag(row['forced_earlier'])
            assert forced(perm,Q(old))==flag(row['forced_earlier_in_expectation'])
        print(name,'sampler cap' if sampler else 'time-independent bound',round(float(tie),7),'strict evidence',row['forced'])

def check(d,strict=False):
    if not __debug__:raise RuntimeError('Run without -O')
    d=Path(d).resolve()
    probes(d,strict)
    decision(d,strict)
    version(d,strict)
    h=coverage(d)
    if strict or (d/'support.csv').exists():support(d)
    if strict or (d/'support_sampler.csv').exists():support(d,True)
    if strict or (d/'sampler_check.csv').exists():
        from sampler_check import PIN
        logged=read(d,'sampler_check.csv')
        assert len(logged)==2
        for name in TAGS:
            s=get(logged,data=name)
            old=get(read(d,'support.csv'),data=name)
            new=get(read(d,'support_sampler.csv'),data=name)
            assert s['sha256']==PIN and old['nodes']==s['nodes']
            assert int(s['degree_zero'])==int(old['never_source_nodes'])
            assert int(s['degree_zero'])+int(s['degree_one'])==int(new['le_one_nodes'])
            assert int(s['degree_two'])>0 and int(s['output_edges'])>=int(s['degree_two'])
            assert int(s['degree_one'])+int(s['degree_two'])<=int(s['lost_first_within_50'])
            assert int(s['lost_first_within_50'])+int(s['output_edges'])<=int(s['events'])
            assert all(flag(s[k]) for k in ('all_rows_checked','all_edge_ids_checked','identical_historical_source'))
    sweep(d,h,strict)

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('folder',nargs='?',default=Path(__file__).resolve().parent,type=Path)
    a.add_argument('--recorded',action='store_true')
    p=a.parse_args()
    check(p.folder,p.recorded)
