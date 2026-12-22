"""Independent BM25 recount using inverted query postings and a stable full-corpus scan."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,csv,json,re,zipfile,math,hashlib
import numpy as np
from external import DATA

def reconstruct(cache,tag):
    s=cache/'extra'/'beir'/(tag+'.zip')
    assert hashlib.sha256(s.read_bytes()).hexdigest()==DATA[tag][0]
    word=re.compile(r'(?u)\b\w\w+\b')
    with zipfile.ZipFile(s) as z:
        def documents():
            with z.open(f'{tag}/corpus.jsonl') as f:
                for line in f:
                    r=json.loads(line)
                    words=word.findall(((r.get('title') or '')+' '+r['text']).lower())
                    yield r['_id'],words
        labels=defaultdict(list)
        with z.open(f'{tag}/qrels/test.tsv') as f:
            for r in csv.DictReader((s.decode() for s in f),delimiter='\t'):
                if int(r['score'])>0:labels[r['query-id']].append(r['corpus-id'])
        qids=sorted(q for q,y in labels.items() if len(y)==1)
        with z.open(f'{tag}/queries.jsonl') as f:
            lookup={r['_id']:r['text'].lower() for r in map(json.loads,f)}
        inv=defaultdict(list)
        for i,q in enumerate(qids):
            for term in set(word.findall(lookup[q])):inv[term].append(i)
        inv={w:np.array(indices,dtype=int) for w,indices in inv.items()}
        df=Counter();length={}
        for doc,t in documents():
            length[doc]=len(t)
            df.update(set(t).intersection(inv))
        n=len(length);mean=sum(length.values())/n
        factor={w:math.log((n+1)/(c+.5)) for w,c in df.items()}
        rank={key:j for j,key in enumerate(sorted(length))}
        out=np.zeros((len(qids),n),'f8',order='F')
        for key,t in documents():
            bias=.3+.9*len(t)/mean
            col=out[:,rank[key]]
            for term,count in Counter(t).items():
                if term in inv:
                    col[inv[term]]+=factor[term]*(count*2.2)/(count+bias)
        picked=[];bm=[];bound=[]
        for i,q in enumerate(qids):
            a=out[i].astype('f4')
            if q in rank:a[rank[q]]=-np.inf
            # Compute the threshold by partition instead of sorting the whole collection.
            edge=np.partition(a,-10)[-10]
            above=np.flatnonzero(a>edge)
            equal=np.flatnonzero(a==edge)
            bound.append(int(len(above)+len(equal)>10))
            ids=sorted(above,key=lambda j:(-a[j],j))+list(equal[:10-len(above)])
            picked.append(ids);bm.append(a[ids])
        return dict(docs=np.array(picked,dtype='i4'),bm25=np.array(bm,dtype='f4'),
                  relevant=np.array([rank.get(labels[k][0],-1) for k in qids],dtype='i4'),
                  self_id=np.array([rank.get(k,-1) for k in qids],dtype='i4'),
                  cutoff_ties=np.array(bound,dtype='i1'))

def verify(folder,base,tag):
    expected=reconstruct(folder,tag)
    with np.load(base/('ext_'+tag+'.npz'),allow_pickle=False) as f:
        for field,t in expected.items():
            z=f['scores'][:,:,1] if field=='bm25' else f[field]
            assert np.array_equal(z,t),(field,int(np.count_nonzero(z!=t)))
    q=len(expected['relevant'])
    row=dict(task=tag,queries=q,candidates=10*q,scored_pairs=q*DATA[tag][1],
             identical_candidate_ids=True,identical_scores=True,identical_cutoff_ties=True,
             identical_target_ids=True)
    print(row,flush=True)
    return row

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    root=Path(sys.argv[1])
    base=Path(sys.argv[2]) if len(sys.argv)>2 else Path('.')
    rows=[verify(root,base,name) for name in DATA]
    with open('external_index.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
