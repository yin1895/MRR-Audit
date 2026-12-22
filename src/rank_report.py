"""Exact fixed-list MRR audit. Usage: python rank_report.py [predictions.npz] --cutoff 10
Required arrays for new data: scores [total candidates,2], indptr [queries+1],
target [queries] giving its zero-based offset in each list, or -1 for an absent
target in a nonempty list (fixed zero contribution for both systems). The two
score columns must refer to the same candidate occurrences in identical order.
No file argument runs an offline MiniLM vs BM25 example from this artifact.
"""
import argparse,json,sys
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from ties import describe,paired

def _check(scores,indptr,target,k):
    x=np.asarray(scores);p=np.asarray(indptr);t=np.asarray(target)
    if x.ndim!=2 or x.shape[1]!=2 or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError('expected two aligned columns of finite real scores')
    if (p.ndim!=1 or p.dtype.kind not in 'iu' or t.ndim!=1 or t.dtype.kind not in 'iu'
        or not len(t) or len(p)!=len(t)+1 or p[0]!=0 or p[-1]!=len(x)
        or np.any(p[1:]<=p[:-1]) or (t.dtype.kind=='i' and np.any(t < -1))
        or np.any(t>=np.diff(p))):
        raise ValueError('check row boundaries and target offsets')
    if not isinstance(k,(int,np.integer)) or k<0:raise ValueError('nonnegative cutoff required')
    return x,p.astype('i8'),t.astype('i8')

@dataclass(frozen=True)
class Interval:
    low:Q
    high:Q
    def __post_init__(self):
        if not -1<=self.low<=self.high<=1:raise ValueError('infeasible gap')
    def winner(self):
        if self.low>0:return 'A'
        if self.high<0:return 'B'
        if self.low==self.high==0:return 'tie'
        return 'unresolved'
    def export(self):
        return dict(low=float(self.low),high=float(self.high),winner=self.winner())

def deletions(rows,interval):
    """Fewest complete lists whose removal can invalidate the original strict sign.
    Assume equal query weights, with at least one query remaining. The endpoints
    may be chosen separately per query. Return None if no deletion suffices.
    """
    if interval.low>0:vals=[l for l,h in rows]
    elif interval.high<0:vals=[-h for l,h in rows]
    else:return 0
    total=sum(vals,Q())
    for i,d in enumerate(sorted(vals,reverse=True)[:-1],start=1):
        total-=d
        if total<=0:return i
    return None

def audit(scores,indptr,target,k=10,*,omissions=False):
    """Uniform mean of one relevant item per list. Zero cutoff means full MRR.
    'shared' permits an arbitrary common priority per query for the two scorers.
    'independent' is conservative even with globally shared tie-breaking IDs.
    An absent target (-1) gets zero in both systems under both policies.
    If present, the mask removes the target contribution iff its score <=0.
    omissions=True also computes the minimum query deletions for each signed gap.
    """
    x,p,t=_check(scores,indptr,target,k)
    r=lambda i:Q(1,int(i)) if k==0 or i<=k else Q()
    sums=[[Q(),Q()] for _ in range(4)]
    stats=[dict(nonpositive=0,tied_target=0,masked_strict_first=0) for _ in range(2)]
    known=0;raw=Q();filtered=Q()
    rows=[[] for _ in sums] if omissions else None
    for l,h,g in zip(p,p[1:],t):
        if g==-1:
            if omissions:
                for part in rows:part.append((Q(),Q()))
            continue
        a,b=[describe(col,int(g)) for col in x[l:h].T]
        on=x[l+g]>0
        for i,v in enumerate((a,b)):
            stats[i]['nonpositive']+=int(not on[i])
            stats[i]['tied_target']+=int(v.ties>0)
            stats[i]['masked_strict_first']+=int(not on[i] and v.rank==1 and v.ties==0)
        aa,ab=r(a.rank+a.ties),r(a.rank)
        ba,bb=r(b.rank+b.ties),r(b.rank)
        lo,hi=paired(a,b,k)[:2] if a.ties and b.ties else (aa-bb,ab-ba)
        plain=(aa-bb,ab-ba)
        gated=(int(on[0])*aa-int(on[1])*bb,int(on[0])*ab-int(on[1])*ba)
        common=(lo,hi)
        both=common if all(on) else gated
        for j,(v,s) in enumerate(zip([plain,gated,common,both],sums)):
            s[0]+=v[0];s[1]+=v[1]
            if omissions:rows[j].append(v)
        if a.ties==b.ties==0:
            known+=1;raw+=plain[0];filtered+=gated[0]
    result=dict(queries=len(t),candidates=len(x),absent_targets=int((t==-1).sum()),cutoff=int(k),A=stats[0],B=stats[1])
    ranges=[Interval(low/len(t),high/len(t)) for low,high in sums]
    for name,(a,b) in zip(('independent','shared'),(ranges[:2],ranges[2:])):
        force={a.winner(),b.winner()}=={'A','B'}
        result[name]=dict(unfiltered=a.export(),mask_nonpositive=b.export(),forced_reversal=force)
    if omissions:
        for j,(family,phase) in enumerate((t,p) for t in ('independent','shared')
                                           for p in ('unfiltered','mask_nonpositive')):
            result[family][phase]['min_deletions_to_lose_sign']=deletions(rows[j],ranges[j])
    result['no_target_ties']=dict(queries=known,unfiltered_gap=float(raw/known) if known else None,
                                  masked_gap=float(filtered/known) if known else None)
    return result

def probe(evaluate,cutoff=10):
    """The callback receives (scores, document_ids, target_index, k).
    IDs may be compared lexicographically. Calls are on a single list.
    Interpret changes under the intended contract, e.g. ID-based ties are
    intentional in some evaluators. This is a diagnostic, not a certificate.
    """
    if cutoff<0:raise ValueError('invalid cutoff')
    tests=[('negative_top',[-1,-2,-3],['a','b','c'],0),
           ('zero_top',[0,-1,-2],['a','b','c'],0),
           ('positive_top',[.75,.5,.25],['a','b','c'],0),
           ('ties_first',[1,1,1],['a','b','c'],0),
           ('ties_last',[1,1,1],['c','b','a'],2),
           ('ties_renamed',[1,1,1],['c','b','a'],0)]
    answers={}
    for label,x,d,t in tests:
        val=float(evaluate(np.array(x,dtype='f4'),d,t,cutoff))
        if not np.isfinite(val) or not 0<=val<=1:raise ValueError('invalid reciprocal rank')
        answers[label]=val
    return dict(answers=answers,sign_sensitive=any(answers[l]!=answers['positive_top']
                    for l in ('negative_top','zero_top')),
             input_order_sensitive=answers['ties_first']!=answers['ties_last'],
             id_sensitive=answers['ties_first']!=answers['ties_renamed'])

def example(folder,k=10,*,task='stack',omissions=False):
    if task in ('fiqa','scifact','arguana'):
        with np.load(folder/('ext_'+task+'.npz'),allow_pickle=False) as z:
            hit=z['docs']==z['relevant'][:,None]
            x=z['scores']
        if np.any(hit.sum(1)>1):raise ValueError('ambiguous target')
        t=np.where(hit.any(1),hit.argmax(1),-1)
        p=np.arange(0,hit.size+1,hit.shape[1],dtype='i8')
        return audit(x.reshape(-1,2),p,t,k,omissions=omissions)
    if task!='stack':raise ValueError('unknown task')
    with np.load(folder/'ir_stack.npz',allow_pickle=False) as z:
        p=z['indptr'];bm=z['scores'][:,3]
    with np.load(folder/'ir_neural_mini.npz',allow_pickle=False) as z:
        assert np.array_equal(p,z['indptr'])
        a=z['raw']
    return audit(np.stack([a,bm],axis=1),p,np.zeros(len(p)-1,dtype=int),k,omissions=omissions)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path,nargs='?')
    parser.add_argument('--task',choices=('stack','fiqa','scifact','arguana'))
    parser.add_argument('--omissions',action='store_true',help='also report exact deletion sensitivity')
    parser.add_argument('--cutoff',type=int,default=10)
    options=parser.parse_args()
    if options.file:
        if options.task:parser.error('specify a file or a bundled task, not both')
        with np.load(options.file,allow_pickle=False) as z:
            result=audit(z['scores'],z['indptr'],z['target'],options.cutoff,omissions=options.omissions)
    else:
        task=options.task or 'stack'
        result=example(Path(__file__).resolve().parent,options.cutoff,task=task,omissions=options.omissions)
        result.update(task=task,labels=['MS MARCO MiniLM-L6-v2 (raw logit)',
                      'BM25 (positive scaling)' if task=='stack' else 'BM25'])
    print(json.dumps(result,indent=2,allow_nan=False))
