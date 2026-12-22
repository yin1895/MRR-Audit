"""Check paired Citation2 responses and ties without model or framework dependencies."""
import csv,itertools,argparse
from pathlib import Path
import numpy as np
from citation_versions import name,TAGS,RELEASES,HERE
from depth_report import table

def bounds(x,target,counts):
    g,e=counts.astype('i8').T
    assert min(g.min(),e.min())>=0 and np.max(g+e)<=1000
    mask=(target>0)
    before=x[0]
    assert np.all((before>0)&(before<=1))
    ranks=np.rint(1./before.astype('f8')).astype('i8')
    assert np.array_equal((1/ranks).astype('f4'),before)
    assert ((ranks>=g+1)&(ranks<=g+e+1)).all()
    assert np.array_equal(x[1],before*mask)
    lower=1/(g+e+1);upper=1/(g+1)
    return dict(old_lo=lower.mean(),old_hi=upper.mean(),
                new_lo=(lower*mask).mean(),new_hi=(upper*mask).mean(),
                exact_old=(1/ranks).mean(),exact_new=(mask/ranks).mean(),
                tied=(e>0).sum(),changed=(~mask).sum(),zero=(target==0).sum(),
                removed_first=((e==0)&(g==0)&~mask).sum(),strict_first=((g+e)==0).sum(),
                masked_top10=((ranks<=10)&~mask).sum())
def summarize(folder,tag,fixture=False):
    a=[]
    for v in RELEASES:
        with np.load(name(folder,tag,v),allow_pickle=False) as f:
            a.append(dict(f))
    old,new=a
    for k in ['tag','score_digest','test_n','source']:assert old[k]==new[k]
    assert str(old['tag'])==tag
    n=int(old['test_n'])
    if not fixture:
        assert len(bytes.fromhex(str(old['score_digest'])))==32
        assert n==86596
        assert float(old['source'])==(-1 if tag=='cosine' else float(old['raw_mean']))
    for key in (['raw','ordinal'] if tag=='cosine' else ['raw','ordinal','sigmoid']):
        for t in a:
            y=t[key]
            assert y.dtype==np.float32 and y.shape==(n,)
            assert abs(float(t[key+'_mean'])-y.astype('f8').mean())<3e-7
    assert np.array_equal(old['ordinal'],new['ordinal'])
    assert np.array_equal(old['ordinal'],old['raw'])
    assert float(old['ordinal_mean'])==float(old['raw_mean'])==float(new['ordinal_mean'])
    metrics=bounds([f['raw'] for f in a],old['target'],old['ties'])
    g,e=old['ties'].astype('i8').T
    rr=2./(2+2*g+e)
    assert np.array_equal(rr.astype('f4'),old['official'])
    d=dict(tag=tag,n=n,before=float(old['raw_mean']),after=float(new['raw_mean']),
           positive=float(new['ordinal_mean']),change=float(new['raw_mean']-old['raw_mean']),
           ogb=rr.mean(),ogb_difference=np.count_nonzero(old['raw']!=old['official']),**metrics)
    if tag!='cosine':
        s=[f['sigmoid'] for f in a]
        natural=bounds(s,old['sig_target'],old['sig_ties'])
        comp=old['sig_changes']
        assert comp.shape==(n,3)
        assert ((old['ties']==old['sig_ties']).all(1)|comp[:,2]).all()
        d.update(sigmoid_before=float(old['sigmoid_mean']),sigmoid_after=float(new['sigmoid_mean']),
            sigmoid_masked=natural['changed'],sigmoid_affected_ranks=np.count_nonzero(s[0]!=old['raw']),
            sigmoid_any_order=comp[:,0].sum(),sigmoid_reversed_order=comp[:,1].sum(),
            sigmoid_target_order=comp[:,2].sum(),sigmoid_ties=natural['tied'])
    d['score_digest']=str(old['score_digest'])
    print(tag,'classes',round(d['before'],7),round(d['after'],7),'OGB',round(d['ogb'],7),
          'removed',d['changed'],'strict first',d['removed_first'],'tied',d['tied'])
    return d

def pair(a,b):
    before=a['exact_old']-b['exact_old'];after=a['exact_new']-b['exact_new']
    lo=a['old_lo']-b['old_hi'];hi=a['old_hi']-b['old_lo']
    u=a['new_lo']-b['new_hi'];v=a['new_hi']-b['new_lo']
    guard=1e-12
    rev=(lo>guard and v<-guard) or (hi<-guard and u>guard)
    return dict(A=a['tag'],B=b['tag'],before=before,after=after,old_lo=lo,old_hi=hi,new_lo=u,new_hi=v,
           flips=before*after<0,all_ties=rev,both_margins=rev and min(abs(before),abs(after))>=.01,
           official=a['ogb']-b['ogb'])
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=HERE)
    p.add_argument('--tags',choices=TAGS,nargs='+',default=TAGS)
    op=p.add_mutually_exclusive_group(required=True)
    op.add_argument('--check',action='store_true')
    op.add_argument('--write',type=Path)
    op.add_argument('--fixture',action='store_true')
    a=p.parse_args()
    if a.fixture:
        summarize(a.folder,'fixture',True)
        return
    if a.check:assert a.tags==TAGS
    scores=[summarize(a.folder,t) for t in a.tags]
    pairs=[pair(x,y) for x,y in itertools.combinations(scores,2)]
    if a.write:a.write.mkdir(parents=True,exist_ok=True)
    for key,rows in [('models',scores),('pairs',pairs)]:
        if rows:table((a.write or a.folder)/('citation_'+key+'.csv'),rows,a.check)
    print('pairs',len(pairs),'flips',sum(z['flips'] for z in pairs),'all ties',sum(z['all_ties'] for z in pairs))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
