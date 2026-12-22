"""Exhaust finite subfamilies with rational arithmetic. Proof in README.md is general."""
from rankcheck import Design
from fractions import Fraction as F
from itertools import combinations,combinations_with_replacement,product
from pathlib import Path
import numpy as np,csv,time

def one_group(z,p,n):
    bad=2*sum(int(z[t]>z[p]) for t in n)+sum(int(z[t]==z[p]) for t in n)
    return F(2,2+bad)

def signatures(sizes,w):
    d=Design(sizes,weights=w)
    probes=list(d.probes())
    for tests in (probes,d.probes('randomized',rounds=11,seed=721)):
        for key,z,ideal in tests:assert ideal==d.exact_value(z),key
    assert len(probes)==2+d.n+len(set(sizes))+max(sizes)
    groups=[]
    for p in range(d.total):
        for k in range(4):
            for n in combinations_with_replacement(range(d.total),k):
                delta=tuple(one_group(z,p,n)-t for _,z,t in probes)
                correct=-1
                for j,start in enumerate(d.start):
                    if p==start and n==tuple(range(start+1,start+1+d.m[j])):correct=j
                groups.append((delta,correct))
    trials=passed=0
    for ratio in [F(1,3),F(1,2),F(2,3)]:
        # Ordered pairs of physical comparisons. Check whole equality signature with exact rationals.
        target={}
        fac=-(1-ratio)/ratio
        for dv,b in groups:target.setdefault(tuple(fac*z for z in dv),[]).append(b)
        for du,a in groups:
            result=target.get(du,[])
            valid=(a>=0 and w[a]==ratio)
            assert len(result)==int(valid)
            if result:assert result[0]==1-a
            passed+=len(result)
        trials+=len(groups)**2
    print('pair census',sizes,list(map(str,w)),trials,passed)
    return ['two_units',str(sizes),str(list(map(str,w))),trials,passed,trials-passed,'0','0']

def mixed():
    # Empty rows have a positive mass cost. Duplicating a whole unit while conserving
    # its weight must be accepted. Empty slots of zero weight are immaterial.
    rng=np.random.default_rng(3281)
    total=0
    for j in range(160):
        n=int(rng.integers(1,10))
        m=rng.integers(1,11,n)
        nums=rng.integers(1,10,n)
        w=[F(int(v),int(nums.sum())) for v in nums]
        d=Design(m,w)
        def duplicate(z):
            value=F(0)
            for p,k,row_weight in zip(d.start,m,w):
                neg=list(range(p+1,p+1+k))[::-1]
                value+=row_weight/3*one_group(z,p,neg)+2*row_weight/3*one_group(z,p,neg)
            return value
        assert d.audit(duplicate).ok
        assert d.audit(duplicate,'randomized',rounds=4,seed=456+j).ok
        total+=1
    return ['row_replication','ragged','rational',total,total,0,'0','0']

def probability(m):
    # Uniform ternary halves. Design places a zero (a tie) at one random position if m is odd.
    pats=[]
    for skip in ([None] if not m%2 else range(m)):
        for plus in combinations([i for i in range(m) if i!=skip],m//2):
            z=np.full(m,-1,'i4')
            if skip is not None:z[skip]=0
            z[list(plus)]=1
            pats.append(z)
    P=np.stack(pats)
    assert np.all(P.sum(1)==0)
    C=np.stack([np.bincount(x,minlength=m) for x in combinations_with_replacement(range(m),m)]).astype('i4')
    wrong=C[(C!=1).any(1)]
    escape=(wrong@P.T==0).mean(1)
    assert escape.max()<=.75
    print('half-pattern',m,'multisets',len(wrong),'escape',escape.max())
    return ['half_test',m,'one_unit',len(wrong),0,len(wrong),'',str(escape.max())]

def main():
    rows=[]
    for m in [[1,1],[2,1],[2,2],[1,3]]:
        for w in [[F(1,2)]*2,[F(1,3),F(2,3)]]:
            rows.append(signatures(m,w))
    rows.append(mixed())
    for m in range(2,9):rows.append(probability(m))
    with open('exact_checks.csv','w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['case','sizes','weights','instances','legal','illegal','misclassified','max_escape_one_round'])
        writer.writerows(rows)
    print('two-unit circuits',sum(x[3] for x in rows[:8]))
if __name__=='__main__':main()
