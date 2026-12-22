"""Post hoc selection-boundary stress and exclusions. No reranking or new scoring."""
import csv,sys
from pathlib import Path
import numpy as np
from deletion import UNIT, endpoints
TASKS=('fiqa','scifact','arguana')

def tokens(cache,folder):
    from external import read
    from ir_neural import fetch
    from tokenizers import Tokenizer
    base=cache/'extra'
    root=fetch(base,'mini')
    tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
    tokenizer.no_padding();tokenizer.no_truncation()
    out={}
    for tag in TASKS:
        corpus,keys,qs,rel=read(base,tag)
        ids=sorted(corpus)
        with np.load(folder/('ext_'+tag+'.npz'),allow_pickle=False) as f:
            pool=f['docs'];info=f['token_stats']
        query_lengths={}
        doc_lengths={}
        def length(s,tab):
            if s not in tab:tab[s]=len(tokenizer.encode(s,add_special_tokens=False).ids)
            return tab[s]
        values=[]
        for q,docs in zip(qs,pool):
            n=length(q,query_lengths)
            # BERT pair structure: [CLS] query [SEP] text [SEP].
            values.append([3+n+length(corpus[ids[j]],doc_lengths) for j in docs])
        a=np.array(values,dtype='i4')
        assert [a.size,a.max(),np.sum(a>512)]==list(info)
        out[tag]=a
    np.savez_compressed(folder/'ext_lengths.npz',**out)
    return out

def analyze(tag,folder,length):
    with np.load(folder/('ext_'+tag+'.npz'),allow_pickle=False) as f:
        scores=f['scores'];gold=f['relevant'];match=f['docs']==gold[:,None];bound=f['cutoff_ties'].astype(bool)
        assert list(f['token_stats'])==[length.size,length.max(),np.sum(length>512)]
    assert length.shape==match.shape and length.min()>=3
    n=len(scores);y=np.where(match.any(1),match.argmax(1),-1)
    rr=[]
    for ver in ('173','174'):
        with np.load(folder/('ext_tm'+ver+'.npz'),allow_pickle=False) as f:r=f[tag+'_rr'][:,:,0]
        rr.append(r[:,0].astype('f8')-r[:,1])
    rr=np.column_stack(rr)
    ties=np.zeros(n,bool)
    extreme=np.array([endpoints(x,i) for x,i in zip(scores,y)],dtype='i8')
    broad=extreme.copy()
    for q,(x,i) in enumerate(zip(scores,y)):
        if i>=0:ties[q]=bool(np.any((x==x[i]).sum(0)>1))
        if not bound[q]:continue
        if gold[q]==-1:
            broad[q]=0
            continue
        # Every top-10 selection still contains all documents strictly
        # above the cut. Any target absent from this selection scored
        # no higher than the cut. The remaining scores are unrestricted.
        threshold=x[i,1] if i>=0 else x[-1,1]
        best=1+int((x[:,1]>threshold).sum())
        assert 1<=best<=10
        broad[q,:,0]=-(UNIT//best)
        broad[q,:,1]=UNIT
    assert np.all(broad[:,:,0]<=extreme[:,:,0]) and np.all(broad[:,:,1]>=extreme[:,:,1])
    short=(length<=512).all(1)
    rows=[]
    for label,keep in [('all',np.ones(n,bool)),('no_boundary_tie',~bound),('no_target_tie',~ties),
            ('no_truncation',short),('all_three',(~bound)&(~ties)&short),('arbitrary_boundary',np.ones(n,bool))]:
        size=int(keep.sum())
        assert size
        stress=label=='arbitrary_boundary'
        observed=rr[keep].mean(0)
        (a,b),(c,d)=(broad if stress else extreme)[keep].sum(0)/(UNIT*size)
        assert a-1e-7<=observed[0]<=b+1e-7 and c-1e-7<=observed[1]<=d+1e-7
        rows.append(dict(task=tag,condition=label,queries=size,hits=int(np.sum(keep&(y>=0))),
            tied_targets=int(np.sum(keep&ties)),cut_ties=int(np.sum(keep&bound)),truncated_lists=int(np.sum(keep&~short)),
            observed_before=observed[0],observed_after=observed[1],before_lo=a,before_hi=b,after_lo=c,after_hi=d,
            forced=bool((a>0 and d<0) or (b<0 and c>0))))
    return rows

def results(folder,d):
    return [row for tag in TASKS for row in analyze(tag,folder,d[tag])]

def check(folder):
    with np.load(folder/'ext_lengths.npz',allow_pickle=False) as z:
        recomputed=results(folder,z)
    with (folder/'external_controls.csv').open(encoding='utf8') as f:
        fields=list(csv.DictReader(f))
    assert len(recomputed)==len(fields)==18
    for a,b in zip(recomputed,fields):
        assert a.keys()==b.keys()
        for k,t in a.items():
            if isinstance(t,(str,bool)):assert str(t)==b[k]
            else:assert abs(t-float(b[k]))<2.e-12,(k,t,b[k])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    root=Path(sys.argv[1])
    folder=Path(sys.argv[2]) if len(sys.argv)>2 else Path.cwd()
    rows=results(folder,tokens(root,folder))
    with (folder/'external_controls.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for row in rows:
        print(row['task'],row['condition'],row['queries'],
            *np.round([row[k] for k in ('observed_before','observed_after','before_lo','after_hi')],6),
            row['forced'],flush=True)
