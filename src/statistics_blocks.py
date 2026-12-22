"""Paired time-block sensitivity. Results on fixed benchmark traces are census means.
Resampling contiguous runs is descriptive, not an assertion that time blocks are IID.
"""
import numpy as np,pandas as pd
import sys,csv
from pathlib import Path
from itertools import combinations

def read(name,partial=False):
    base=pd.read_csv('baselines_'+name+'.csv')
    q=base[base.score=='recency_online'].copy()
    ix=q.start.to_numpy()
    n=q.n.to_numpy()
    curves={}
    def add(key,z):
        assert np.array_equal(ix,z.start) and np.array_equal(n,z.n)
        curves[key]=np.asarray(z[['correct','only_bad_reducer']],dtype=float)
    for s,t in base.groupby('score',sort=False):add(s,t)
    old=pd.read_csv('blocks_'+name+'.csv').rename(columns={'B':'n','offset':'start'})
    for s in ('train_pop','rare','random','tie','additive_pop'):add(s,old[old.score==s])
    np.testing.assert_allclose(curves['train_pop'],curves['popularity_frozen'],atol=1e-7,rtol=0)
    for seed in (101,102,103):add('head'+str(seed),pd.read_csv(f'trained_{name}_{seed}.csv'))
    seeds=[]
    for seed in (123,124,125):
        file=Path(f'sthn_{name}_{seed}_2_0_0.csv')
        if partial and not file.is_file():continue
        key='STHN'+str(seed);seeds.append(key)
        add(key,pd.read_csv(file).rename(columns={'mrr':'correct','example_reducer':'only_bad_reducer'}))
    assert len(set(ix))==len(ix)
    assert (np.diff(ix)==n[:-1]).all() and n.sum()==dict(github=2624932,software=223471)[name]
    radii=pd.read_csv('pooled.csv')
    z=radii[(radii.data==name)&(radii.path=='repaired')]
    assert z.exact_wiring.astype(str).eq('True').all()
    bysize=z.set_index('B').gamma
    roundoff=float(np.average(bysize.loc[n],weights=n))+1e-11
    if seeds:curves['STHN_avg']=np.mean([curves[k] for k in seeds],axis=0)
    return curves,n,seeds,roundoff

def sample(v,n,k,rng,num=5000):
    starts=np.arange(0,len(n),k)
    means=np.add.reduceat(v*n[:,None],starts,axis=0)
    sizes=np.add.reduceat(n,starts)
    # Draw paired clusters with replacement. Use identical indices for both paths.
    prob=np.full(len(starts),1/len(starts))
    draws=[]
    for i in range(0,num,100):
        z=rng.multinomial(len(starts),prob,size=min(num-i,100))
        draws.append((z@means)/(z@sizes)[:,None])
    return np.percentile(np.vstack(draws),[2.5,97.5],axis=0)

def summarize(name,partial=False):
    curves,n,seeds,eps=read(name,partial)
    kset=([1,10,25] if name=='software' else [1,10,50])
    def avg(x):return np.average(x,weights=n,axis=0)
    def score(x):return dict(zip(('correct','public'),avg(x)))
    scores=[];gaps=[];boots=[];legacy=[]
    for label,y in curves.items():
        scores.append(dict(data=name,predictor=label,queries=int(n.sum()),batches=len(n),
                          **score(y),correct_equal_batches=y[:,0].mean(),public_equal_batches=y[:,1].mean()))
    all_pairs=list(combinations([s for s in curves if s not in ('train_pop','STHN_avg')],2))
    focus=[('train_pop','rare')]+[(s,'recency_online') for s in (seeds+(['STHN_avg'] if seeds else []))]
    focus+= [('popularity_frozen','edge_frequency_frozen'),('edge_frequency_frozen','recency_online')]
    for a,b in focus+[v for v in all_pairs if v not in focus and v[::-1] not in focus]:
        v=curves[a]-curves[b]
        x,y=avg(v)
        first,second=np.array_split(np.arange(len(v)),2)
        halves=[np.average(v[i],weights=n[i],axis=0) for i in (first,second)]
        gaps.append(dict(data=name,A=a,B=b,correct=x,public=y,flip=x*y<0,
                         correct_equal_batches=v[:,0].mean(),public_equal_batches=v[:,1].mean(),
                         first_correct=halves[0][0],first_public=halves[0][1],
                         second_correct=halves[1][0],second_public=halves[1][1],
                         positive_correct_batches=int((v[:,0]>0).sum()),
                         positive_public_batches=int((v[:,1]>0).sum()),batches=len(v),
                         worst_rounding_gap=2*eps,above_rounding=abs(x)>2*eps))
    # Joint percentile intervals for all named contrasts, with a common resampling plan.
    v=np.column_stack([curves[a]-curves[b] for a,b in focus])
    for k in kset:
        low,high=sample(v,n,k,np.random.default_rng(70522+k))
        for i,(a,b) in enumerate(focus):
            boots.append(dict(data=name,A=a,B=b,block_batches=k,num_blocks=(len(n)+k-1)//k,
                              draws=5000,seed=70522+k,
                              correct_low=low[i*2],correct_high=high[i*2],
                              public_low=low[i*2+1],public_high=high[i*2+1]))
    base=pd.read_csv('baselines_'+name+'.csv')
    for tag,z in base.groupby('score'):
        legacy.append(dict(data=name,predictor=tag,queries=int(n.sum()),
            correct=avg(z.correct.to_numpy()),v080=avg(z.v080.to_numpy()),public=avg(z.only_bad_reducer.to_numpy()),
            max_abs_f32_correct=float(abs(z.correct-z.f64).max()),
            max_abs_f32_public=float(abs(z.only_bad_reducer-z.broadcast_f64).max())))
    for g in gaps:
        if g['A']=='STHN_avg' or (g['A']=='train_pop' and g['B']=='rare'):
            print(name,g['A'],g['B'],g['correct'],g['public'],g['flip'])
    return scores,gaps,boots,legacy

if __name__=='__main__':
    partial='--partial' in sys.argv
    tabs=[summarize(k,partial) for k in ['software','github']]
    for tag,rows in zip(['scores','gaps','sensitivity','historical'],zip(*tabs)):
        pd.DataFrame(rows[0]+rows[1]).to_csv(('preview_' if partial else '')+tag+'.csv',index=False)
