"""Finite checks of the relative-error theorem, not a simulation of its proof."""
from fractions import Fraction as Q
from itertools import combinations_with_replacement as multi, product
from math import lcm
from pathlib import Path
import csv,sys
import numpy as np
import relative as rel
from robust import gen

def orders(B,m,g):
    z=gen(B,m,0,seed=0)
    x,y=(next(z)[1].ravel() for _ in range(2))
    for a in [Q(0),Q(1,2),Q(1)]:
        for u,v in product(range(len(x)),repeat=2):
            allowed=(u%(m+1)==0 and v%(m+1)!=0 and u//(m+1)==v//(m+1)) or (u==v and a==0)
            d=max(a if t[u]==t[v] else int(t[u]<t[v]) for t in [x,y])
            f=1-Q(d)/((1+d)*B)
            assert ((1+g)*f>=1-g)==allowed

def family(d):
    B,m,t=d.B,d.m,d.width
    yield np.ones((1,B*m),dtype=int)
    for bit in range(d.cuts):
        left=np.repeat(((np.arange(B)>>bit)&1),m)[None,:]
        yield left
        yield 1-left
    if d.width==m:
        for part in range(d.blocks):
            l=part*m//d.blocks;r=(part+1)*m//d.blocks
            M=[s for s in product([0,1],repeat=r-l) if d.low<=sum(s)<=d.high]
            masks=np.array(list(product(M,repeat=B)),int)
            z=np.zeros((len(masks),B,m),int)
            z[:,:,l:r]=masks
            yield z.reshape(-1,B*m)
    else:
        for j in range(0,m,t):
            k=min(t,m-j)
            masks=np.array(list(product([0,1],repeat=B*k))).reshape(-1,B,k)
            q=np.zeros((len(masks),B,m),int)
            q[:,:,j:j+k]=masks
            q[:,:,(np.arange(t)+j+k)%m]=1
            yield q.reshape(-1,B*m)

def census(B,m,cap,band,g,parts=1):
    d=rel.design(B,m,g,window=band,parts=parts)
    assert cap>=m and d.cuts==(B-1).bit_length()
    orders(B,m,g)
    units=np.array([np.bincount(c,minlength=B*m) for n in range(cap+1)
                    for c in multi(range(m*B),n)],int)
    truth=np.repeat(np.eye(B,dtype=int),m,axis=1)
    expected=sorted([int(np.flatnonzero((units==v).all(1))[0]) for v in truth])
    scale=lcm(*range(1,2+max(m,cap)))
    worst=Q(0); systems=0;correct=0
    for K in range(1,B+1):
        ids=np.array(list(multi(range(len(units)),K)),int)
        ref=(ids==expected).all(1) if K==B else np.zeros(len(ids),bool)
        escape=np.ones(len(ids),dtype='i8')
        total=1
        for x in family(d):
            table=scale//(1+units@x.T)
            want=K*(scale//(1+truth@x.T)).sum(0)
            for start in range(0,len(ids),512):
                block=ids[start:start+512]
                got=B*table[block].sum(axis=1)
                # Most permissive response lying in both relative intervals.
                compatible=(abs(got-want)*g.denominator<=(got+want)*g.numerator)
                escape[start:start+len(block)]*=compatible.sum(1)
            total*=len(x)
        assert (escape[ref]==total).all()
        danger=Q(int(escape[~ref].max()),int(total))
        assert danger<=1-d.detect
        systems+=len(ids);correct+=int(ref.sum());worst=max(worst,danger)
    return dict(B=B,m=m,cap=cap,scheme=('window'+str(parts)) if band else 'anchors',gamma=str(g),
                systems=systems,correct=correct,worst_round=str(worst),proved=str(1-d.detect))

def check_for_lower():
    # Vectors of strict wins, ties, and losses for the three shared conventions.
    done=0
    for B,m in [(1,4),(2,3),(3,2)]:
        for a in (0,1,2):
            for v in product(sorted(set([0,a,2])),repeat=B*m):
                rows=np.array(v).reshape(B,m)
                for row in rows:
                    d=Q(int(row.sum()),2)
                    for j,k in product(range(m),repeat=2):
                        if j==k:continue
                        e=d+Q(int(row[k]-row[j]),2)
                        delta=abs(1/(1+e)-1/(1+d))
                        if d:assert delta<=1/(d*(1+d))
                        else:assert delta==0
                        done+=1
    print('per-row replacement inequalities',done)

def exercise():
    for B in (1,2,5,6):
        for m in [2,3,6,11]:
            for g in (Q(0),Q(1,19*B),Q(1,200*B)):
                d=rel.design(B,m,g)
                for name,x,want in rel.probes(d,seed=12):
                    d2=(x[:,1:]>x[:,:1]).sum(1)+(x[:,1:]>=x[:,:1]).sum(1)
                    assert want==sum(Q(2,2+int(c)) for c in d2)/B
                def fn(x):
                    z=(x[:,1:]>x[:,:1]).sum(1)
                    return rel.target(z)*(1+g)
                assert rel.audit(fn,d,seed=12).passed
    d=rel.design(600,1000,rel.tree_gamma(600),window=(430,500))
    assert d.calls==44 and d.risk<=Q(1,2**20) and (1-d.detect)**20>Q(1,2**20)
    assert rel.audit(rel.reference,d,seed=127).passed
    # A callback may mutate its argument; subsequent probes must remain valid.
    def bad(x):
        x[0,1]=x[0,2]
        return rel.reference(x)
    assert not rel.audit(bad,d,seed=127).passed
    for window in [(500,500),(10,20),(420,500),(0,1000)]:
        try:rel.design(600,1000,rel.tree_gamma(600),window=window)
        except ValueError:pass
        else:raise AssertionError('nonseparating or impractical window')
    for exponent,parts,window,length in [(18,2,(190,250),67),(32,3,(143,175),86)]:
        d=rel.design(600,1000,Q(exponent,2**24-exponent),window=window,parts=parts)
        assert d.calls==length and d.risk<=Q(1,2**20)
        assert rel.audit(rel.reference,d,seed=103).passed
        # Each negative must have one designated block in each sweep.
        tracked=set()
        for name,x,want in rel.probes(d,14):
            if name.startswith('columns-0-'):
                cols=set(np.flatnonzero((x[:,1:]>0).any(0)))
                assert not tracked.intersection(cols)
                tracked.update(cols)
        assert len(tracked)==1000
    print('design and edge cases passed')

def main():
    exercise();check_for_lower()
    rows=[]
    for b,m,cap in [(1,3,6),(2,2,5),(2,3,4),(3,2,3)]:
        for band,g in [(None,Q(1,19*b)),((1,m),Q(1,100*b)),((0,m),Q(0))]:
            row=census(b,m,cap,band,g);print(row,flush=True);rows.append(row)
    for b,m,cap in [(1,4,4),(2,4,4),(1,5,5)]:
        row=census(b,m,cap,(0,2),Q(1,1000*b),2);print(row,flush=True);rows.append(row)
    with open('relative_verify.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('checked systems',sum(row['systems'] for row in rows))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
