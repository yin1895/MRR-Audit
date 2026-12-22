"""Independent exhaustive test using all pairs of ternary absolute scores, including masking."""
from itertools import product,permutations,combinations
import csv
from pathlib import Path
import sys
import numpy as np
from rank_report import audit,probe,example
from math import lcm

def exhaustive():
    pairs=0
    for n in (1,2,3,4):
        weight=lcm(*range(1,n+1))
        rows=list(product([-1,0,1],repeat=n))
        for t in sorted({0,n-1}):
            orders=list(permutations(range(n)))
            for k in (0,*range(1,n)):
                def score(x,perm):
                    ranked=sorted(perm,key=lambda j:-x[j])
                    r=1+ranked.index(t)
                    return weight//r if k==0 or r<=k else 0
                y=np.array([[score(x,p) for p in orders] for x in rows])
                z=y*(np.array(rows)[:,[t]]>0)
                for i,a in enumerate(rows):
                    for h,b in enumerate(rows):
                        pred=audit(np.array([a,b]).T,[0,n],[t],k)
                        for key,w in [('unfiltered',y),('mask_nonpositive',z)]:
                            for link in ('independent','shared'):
                                q=pred[link][key]
                                d=w[i]-w[h] if link=='shared' else w[i,:,None]-w[h,None,:]
                                assert q['low']==int(d.min())/weight and q['high']==int(d.max())/weight
                                assert q['winner']==('A' if d.min()>0 else 'B' if d.max()<0
                                      else 'tie' if d.max()==d.min()==0 else 'unresolved')
                        pairs+=1
    print('Masked and unmasked exhaustive comparisons',pairs)
def omission_check():
    from fractions import Fraction
    from rank_report import Interval,deletions
    checks=0
    choices=[(-2,-1),(-1,2),(0,0),(0,1),(1,2),(2,2)]
    for n in (1,2,3,4,5):
        for assignments in product(choices,repeat=n):
            pairs=[(Fraction(l,2),Fraction(h,2)) for l,h in assignments]
            bounds=Interval(*(sum(v)/n for v in zip(*pairs)))
            if bounds.low<=0<=bounds.high:expected=0
            else:
                active=[x if bounds.low>0 else -y for x,y in assignments]
                expected=next((n-r for r in range(n-1,0,-1)
                               if any(sum(c)<=0 for c in combinations(active,r))),None)
            assert deletions(pairs,bounds)==expected
            checks+=1
    x=np.array([[1,1],[0,0],[.5,0],[.2,.3]])
    h=audit(x,[0,2,4],[-1,1],k=1,omissions=True)
    assert h['absent_targets']==1 and h['independent']['unfiltered']['high']==-.5
    assert h['independent']['unfiltered']['min_deletions_to_lose_sign']==1
    z=audit(x,[0,2,4],[-1,-1],k=1,omissions=True)
    assert z['independent']['unfiltered']['winner']=='tie'
    assert z['no_target_ties']['queries']==0 and z['A']['nonpositive']==0
    assert z['shared']['mask_nonpositive']['min_deletions_to_lose_sign']==0
    print('Verified removal counts against all retained subsets in',checks,'cases and absent targets')

def smoke():
    x=np.array([[1,1],[0,0],[.5,0],[.2,.3]])
    s=audit(x,[0,2,4],[0,1],k=1)
    assert s['independent']['unfiltered']['winner']=='B'
    for a,b,c,k in [(x,[0,2,4],[0,-2],1),(x,[1,2,4],[0,0],1),(x,[0,2,4],[0,2],1),(x,[0,3,2,4],[0,0,1],1),
                    (x.T,[0,2,4],[0,0],1),(x,[0,2,4],[1,0],-1),
                    (x,[0,2,4],[.2,.3],1),(np.array([[1,np.nan]]),[0,1],[0],1)]:
        try:audit(a,b,c,k)
        except ValueError:continue
        raise AssertionError('accepted invalid input')
    def ordered(s,d,t,k,by_id=False):
        r=1+sorted(range(len(s)),reverse=True,key=lambda i:(s[i],d[i]) if by_id else s[i]).index(t)
        return 1/r if not k or r<=k else 0.
    base=probe(ordered)
    ident=probe(lambda *a:ordered(*a,by_id=True))
    masked=probe(lambda s,d,t,k:ordered(s,d,t,k) if s[t]>0 else 0.)
    assert base['input_order_sensitive'] and not base['id_sensitive'] and not base['sign_sensitive']
    assert ident['id_sensitive'] and not ident['input_order_sensitive'] and not ident['sign_sensitive']
    assert masked['sign_sensitive']
    print('Callback and input tests passed')
def crosscheck(folder):
    with np.load(folder/'ir_stack.npz',allow_pickle=False) as f:p=f['indptr']
    with np.load(folder/'ir_modern.npz',allow_pickle=False) as f:
        x=f['scores'][:,:,0];tags=list(f['names'])
    with (folder/'ir_version_pairs.csv').open() as f:
        table={(v['A'],v['B'],int(v['cutoff'])):v for v in csv.DictReader(f)}
    for i,j in combinations(range(len(tags)),2):
        for k in (10,0):
            report=audit(x[:,[i,j]],p,np.zeros(len(p)-1,dtype=int),k)['independent']
            expected=table[tags[i],tags[j],k]
            for phase,field in [('unfiltered','before'),('mask_nonpositive','after')]:
                for side,end in [('low','lo'),('high','hi')]:
                    assert abs(report[phase][side]-float(expected[field+'_'+end]))<2.e-12
            assert report['forced_reversal']==(expected['flips_all_tie_rules']=='True')
    print('Exact rational decisions agree with separately calculated arrays for 42 comparisons')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    smoke()
    omission_check()
    exhaustive()
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    crosscheck(folder)
    r=example(folder)
    assert r['independent']['forced_reversal'] and r['A']['masked_strict_first']==29
    assert r['no_target_ties']['queries']==2069
    print('Offline example verified')
