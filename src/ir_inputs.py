"""Two disjoint retrieval pools with one relevant document. See README.md."""
from pathlib import Path
import csv,sys,math,hashlib,re,collections,time
import numpy as np
HERE=Path(__file__).resolve().parent
TASKS={'stack':('StackOverflowDupQuestions','59a2f28b426c15633c5d1cc9e2d2c214f1dcdc3c','test',2577),
       'web':('WebLINXCandidatesReranking','ca5300145e6d48292969f994397ae138523d8f0c','test_iid',1422)}
SCORERS=('unigram','bigram','both','BM25')
PINS={x.split()[1]:x.split()[0] for x in (HERE/'ir_inputs.sha256').read_text().splitlines()}

def load_inputs(cache,wheels=False):
    folder=Path(cache)/'extra'
    folder.mkdir(exist_ok=True,parents=True)
    for name,h in PINS.items():
        if name.endswith('.whl')!=wheels:continue
        p=folder/name
        if not p.exists():
            import requests
            if wheels:
                pkg,version=name.split('-')[:2]
                r=requests.get(f'https://pypi.org/pypi/{pkg}/{version}/json',timeout=30)
                r.raise_for_status()
                record=next(v for v in r.json()['urls'] if v['filename']==name)
                assert record['digests']['sha256']==h
                url=record['url']
            else:
                key,section=p.stem.split('-')
                _,rev,split,_=next(r for r in TASKS.values() if r[0]==key)
                url=f'https://huggingface.co/datasets/mteb/{key}/resolve/{rev}/{section}/{split}-00000-of-00001.parquet'
            r=requests.get(url,timeout=90)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest()!=h:raise ValueError('changed remote content: '+name)
            p.write_bytes(r.content)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError('local checksum: '+name)
    return folder

TOKEN=re.compile(r'(?u)\b\w\w+\b')
def features(s):
    words=TOKEN.findall(s.lower())
    return collections.Counter(words),collections.Counter(zip(words,words[1:]))

def idfs(docs):
    df=collections.Counter()
    n=len(docs);length=0
    for text in docs.values():
        u,g=features(text);length+=sum(u.values())
        df.update(u.keys())
        df.update(g.keys())
    idf={k:1+math.log((1+n)/(1+v)) for k,v in df.items()}
    bm={k:math.log(1+(n-v+.5)/(v+.5)) for k,v in df.items() if isinstance(k,str)}
    return idf,bm,length/n

def score(query,docs,idf,bm,avg):
    def vectorize(t):
        return {k:v*idf[k] for k,v in t.items() if k in idf}
    squared=lambda v:math.fsum(q*q for q in v.values())
    dot=lambda t,u:math.fsum(q*u.get(k,0.) for k,q in t.items())
    cos=lambda num,l1,l2:num/math.sqrt(l1*l2) if l1*l2 else 0.
    q1,q2=map(vectorize,features(query))
    a,b=map(squared,(q1,q2))
    out=[]
    for doc in docs:
        w,g=features(doc)
        size=sum(w.values())
        fix=1.2*(.25+.75*size/avg)
        z=math.fsum(bm[k]*2.2*v/(v+fix) for k,v in w.items() if k in q1)
        d1,d2=map(vectorize,(w,g))
        x,y=map(squared,(d1,d2))
        p,r=dot(d1,q1),dot(d2,q2)
        out.append((cos(p,x,a),cos(r,y,b),cos(p+r,x+y,a+b),z))
    return np.asarray(out,'f4')

def run(folder,name):
    import polars as pl
    key,rev,split,n=TASKS[name]
    def table(which):return pl.read_parquet(folder/f'{key}-{which}.parquet').iter_rows()
    docs={i:text for i,text,title in table('corpus') if title==''}
    queries=dict(table('queries'))
    rows=list(table('top_ranked'))
    qrels=collections.defaultdict(dict)
    for q,d,v in table('data'):
        assert v in (0,1) and d not in qrels[q]
        qrels[q][d]=v
    assert len(queries)==len(rows) and set(queries)==set(qrels)=={q for q,_ in rows}
    flat=[k for _,ids in rows for k in ids]
    assert len(flat)==len(docs) and set(flat)==set(docs) # globally disjoint identifiers
    indptr=[0];scores=[];ordinal=[]
    tic=time.perf_counter()
    stats=idfs(docs)
    print(name,len(docs),'documents,',len(stats[0]),'types, seconds',time.perf_counter()-tic,flush=True)
    for q,ids in rows:
        r=qrels[q]
        assert set(ids)==set(r) and len(ids)==len(r)
        if sum(r.values())!=1 or len(ids)<2:continue
        assert r[ids[0]]==1
        # Preserve the exact lexicographic ordering of the published ID strings.
        order={k:j for j,k in enumerate(sorted(ids))}
        ordinal.extend(order[k] for k in ids)
        scores.append(score(queries[q],[docs[d] for d in ids],*stats))
        indptr.append(len(ordinal))
        if len(scores)%500==0:print(name,len(scores),round(time.perf_counter()-tic,1),flush=True)
    assert len(scores)==n and max(ordinal)<32767
    x=np.vstack(scores)
    assert np.isfinite(x).all() and np.min(x)>=0 and len(x)==len(ordinal)
    # A power of two rescales each scorer without changing any float comparison.
    scale=np.exp2(np.ceil(np.log2(np.maximum(x.max(0),1)))).astype('f4')
    assert np.array_equal((x/scale)*scale,x)
    np.savez_compressed('ir_'+name+'.npz',scores=x/scale,scale=scale,ordinal=np.array(ordinal,'i2'),
                        indptr=np.array(indptr,'i4'))
    print(name,len(scores),len(ordinal),'scales',scale,round(time.perf_counter()-tic,1),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    root=load_inputs(sys.argv[1])
    for tag in TASKS:run(root,tag)
