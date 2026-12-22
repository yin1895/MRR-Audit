"""A conservative post-hoc ceiling using only nodes with no outgoing edge anywhere.
Scope and frozen comparisons are in README.md. No statistic here enters a model.
"""
from pathlib import Path
import csv,sys
import numpy as np
from trace import edges,test,candidates

TASKS=('software','github','forum','myket')
def table(d,name):
    with (d/(name+'.csv')).open(newline='',encoding='utf8') as f:
        return {q['data']:q for q in csv.DictReader(f)}

def measure(root,tag,q,m,max_degree=0):
    a=edges(root,tag)
    v=a[test(a):,2]
    z=candidates(root,tag,a)
    assert z.shape==(q,m) and len(v)==q
    n=int(a[:,1:3].max())+1
    inactive=np.bincount(a[:,1],minlength=n)<=max_degree
    known=tag in ('software','github')
    if known:types=np.load(root/('thgl-'+tag+'-types.npy'),allow_pickle=False)
    count=np.zeros(m+2,dtype='i8')
    diff=0
    for l in range(0,q,2048):
        h=min(q,l+2048)
        positive=inactive[v[l:h]]
        peers=inactive[z[l:h]]&positive[:,None]
        if known:diff+=int((peers & (types[z[l:h]]!=types[v[l:h],None])).sum())
        count+=np.bincount(1+peers.sum(1),minlength=m+2)
    assert count.sum()==q and count[0]==0
    return count[1:],int(inactive.sum()),int(inactive[v].sum()),diff if known else ''

def run(root,d,degree=0):
    assert degree in (0,1)
    if degree:
        from sources import check
        cpp=(check(root)/'modules/sampler_core.cpp').read_text(encoding='utf8')
        assert 'k > std::max(s_search, e_search - neighs); k--' in cpp
        assert 's_search = ts_ptr[num_history - 1 - i][n];' in cpp
    cases=table(d,'thgl_coverage');versions=table(d,'history_summary')
    rows=[];freq=[]
    for tag in TASKS:
        item=cases[tag]
        q,m=int(item['queries']),int(item['m'])
        h,ne,nt,diff=measure(root,tag,q,m,degree)
        edge=float(item['edge'])
        k=np.arange(1,m+2)
        t,r=np.stack([2/(k+1),np.cumsum(1./k)/k])@h/q
        assert r>=t-1.e-12
        if not degree:
            assert t>=float(item['cap'])-1.e-12
            assert nt<=int(item['empty_positive'])
        else:
            original=table(Path('.'),'support')[tag]
            assert t<=float(original['tie_ceiling'])+1.e-12
            assert int(original['never_source_target'])<=nt
        test=lambda low,mid:bool(low+1.e-4<mid<.5-1.e-4)
        past=float(versions[tag]['before200']) if tag in versions else None
        result=dict(data=tag,nodes=int(item['nodes']),queries=q,m=m,never_source_nodes=ne,
            never_source_target=nt,queries_with_peers=h[1:].sum(),peers=(k-1)@h,
            different_type=diff,tie_ceiling=t,exchange_ceiling=r,reference=edge,
            forced=test(t,edge),forced_in_expectation=test(r,edge),
            before200=past,forced_earlier=test(t,past) if past is not None else '',
            forced_earlier_in_expectation=test(r,past) if past is not None else '')
        if degree:
            result['le_one_nodes']=result.pop('never_source_nodes')
            result['le_one_target']=result.pop('never_source_target')
        print(result,flush=True)
        rows.append(result)
        for i,b in enumerate(h):freq.append(dict(data=tag,k=i+1,queries=b))
    key='support_sampler' if degree else 'support'
    for name,data in [(key,rows),(key+'_hist',freq)]:
        with open(name+'.csv','w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    for degree in (0,1):run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path.cwd(),degree)
