"""All paired decisions, shared-key ranges and exact numbers of changed lists."""
from pathlib import Path
from fractions import Fraction as Q
from itertools import combinations
import sys
import numpy as np
from ir_replay import inputs,output,FIELDS
from ir_inputs import SCORERS,TASKS
from ties import describe,paired,witnesses

def need(initial,bounds):
    """Fewest independent query edits for a strict reversal. -1 means impossible."""
    n=len(initial)
    gap=sum(initial,Q())
    if gap==0:return 0
    gain=[a-b[0] if gap>0 else b[1]-a for a,b in zip(initial,bounds)]
    assert min(gain)>=0
    rem=abs(gap)
    for i,v in enumerate(sorted(gain,reverse=True),1):
        rem-=v
        if rem<0:return i
    return -1

def rank_vectors(root,tag):
    with np.load(root/f'ir_replay_{tag}.npz',allow_pickle=False) as f:
        z=f['out'];assert tuple(f['fields'])==FIELDS
    a=[(list(map(describe,x)),ids) for x,ids in inputs(root,tag)]
    assert len(a)==len(z)
    return z,a

def run(root):
    all_rows=[];effect=[]
    for tag in TASKS:
        out,info=rank_vectors(root,tag)
        n=len(out)
        for c,k in enumerate((10,0)):
            for i,j in combinations(range(len(SCORERS)),2):
                scores=out[:,i,c,:]-out[:,j,c,:]
                contrasts=dict(zip(FIELDS,scores.mean(0)))
                lo0=float(np.mean(out[:,i,c,1]-out[:,j,c,0]))
                hi0=float(np.mean(out[:,i,c,0]-out[:,j,c,1]))
                def rr(a):
                    return Q(1,int(a)) if k==0 or a<=k else Q()
                intervals=[];older=[];recent=[];overlap=0
                for p,(models,ids) in enumerate(info):
                    a,b=models[i],models[j]
                    lo,hi,*rest=paired(a,b,k)
                    if a.ties and b.ties:overlap+=int((a.peers & b.peers).any())
                    intervals.append((lo,hi))
                    older.append(rr(a.rank)-rr(b.rank))
                    def new(u):return rr(u.rank+int((u.peers & (ids>ids[0])).sum()))
                    recent.append(new(a)-new(b))
                    assert abs(float(recent[-1])-scores[p,FIELDS.index('mteb_id')])<1e-12
                    assert abs(float(older[-1])-scores[p,FIELDS.index('mteb_old')])<1e-12
                    if a.ties+b.ties:
                        for order,bound in zip(witnesses(a,b,k),(lo,hi)):
                            prior=order[:np.flatnonzero(order==0)[0]]
                            def value(v):return rr(v.rank+int(v.peers[prior].sum()))
                            assert value(a)-value(b)==bound
                lo,hi=[float(sum(e,Q())/n) for e in zip(*intervals)]
                assert lo0-1e-12<=lo<=hi<=hi0+1e-12
                for col in FIELDS[:8]:assert lo-1e-12<=contrasts[col]<=hi+1e-12
                x=need(older,intervals);y=need(recent,intervals)
                basic=dict(data=tag,A=SCORERS[i],B=SCORERS[j],queries=n,cutoff=k)
                r=dict(**basic,overlap=overlap,unrelated_low=lo0,unrelated_high=hi0,
                       low=lo,high=hi,unrelated_safe=lo0>0 or hi0<0,shared_safe=lo>0 or hi<0,
                       old_min_edits=x,new_min_edits=y,**contrasts)
                all_rows.append(r)
                for first,after in [('mteb_old','mteb_old_rev'),('mteb_old','mteb_id'),
                       ('mteb_id','mteb_rename'),('st_bi','st_cross'),('tm','tm_positive')]:
                    u,v=contrasts[first],contrasts[after]
                    effect.append(dict(**basic,left=first,right=after,gap_before=u,gap_after=v,flip=u*v<0,
                           strong=u*v<0 and min(abs(u),abs(v))>=.01))
                if k:print(tag,SCORERS[i],SCORERS[j],round(lo0,5),round(hi0,5),'->',
                       round(lo,5),round(hi,5),'edits',x,y,'overlap',overlap)
    output('ir_pairs',all_rows)
    output('ir_interventions',effect)
    for tag in TASKS:
        for k in (10,0):
            strong=[s for s in effect if s['data']==tag and s['cutoff']==k and s['strong']]
            print(tag,k,'large sign changes',[(s['A'],s['B'],s['left'],s['right']) for s in strong])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
