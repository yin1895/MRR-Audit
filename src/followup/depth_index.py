"""Independent sparse BM25 reconstruction, plus full-corpus target tie blocks.

Run separately from the posting-list retriever. Never change a stored pool.
Requires SciPy for reconstruction only.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,csv,hashlib,json,math,re,zipfile
import numpy as np
from depth import DATA,QUORA,TASKS,DEPTHS,HERE

def generate(cache,folder,tag,dest):
    from scipy.sparse import csr_matrix
    path=cache/'beir'/(tag+'.zip')
    pin=QUORA if tag=='quora' else DATA[tag][0]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==pin
    tokens=re.compile(r'(?u)\b\w\w+\b').findall
    with zipfile.ZipFile(path) as f:
        def lines(field):
            with f.open(tag+'/'+field+'.jsonl') as stream:
                for line in stream:
                    row=json.loads(line)
                    yield str(row['_id']),tokens(((row.get('title') or '')+' '+row['text']).lower())
        positives=defaultdict(set)
        with f.open(tag+'/qrels/test.tsv') as qrels:
            for t in csv.DictReader((s.decode() for s in qrels),delimiter='\t'):
                if int(t['score'])>0:positives[t['query-id']].add(t['corpus-id'])
        keys=sorted(k for k,v in positives.items() if len(v)==1)
        words=dict(lines('queries'))
        voc={w:i for i,w in enumerate(sorted(set(w for q in keys for w in words[q])))}
        totals={};counts=Counter()
        for doc,ts in lines('corpus'):
            assert doc not in totals
            totals[doc]=len(ts)
            counts.update(set(ts).intersection(voc))
        n=len(totals);length=sum(totals.values())/n
        ids={d:j for j,d in enumerate(sorted(totals))}
        idf={w:math.log((n+1)/(df+.5)) for w,df in counts.items()}
        def matrix(data,rows):
            z=[];j=[];ptr=[0]
            for row in data:
                for w,t in sorted(row.items()):
                    j.append(voc[w]);z.append(t)
                ptr.append(len(j))
            return csr_matrix((np.array(z,'f8'),np.array(j,'i4'),np.array(ptr,'i4')),shape=(rows,len(voc)))
        def weights():
            for doc,ts in lines('corpus'):
                a=.3+.9*len(ts)/length
                yield {w:idf[w]*(2.2*v)/(v+a) for w,v in Counter(ts).items() if w in voc}
        docs=matrix(weights(),n)
        docs=docs[np.argsort([ids[k] for k in totals])].T.tocsr()
        queries=matrix(({w:1 for w in words[q]} for q in keys),len(keys))
    print(tag,'V',len(voc),'documents',docs.shape,'queries',queries.shape,flush=True)
    truth=np.array([ids.get(next(iter(positives[q])),-1) for q in keys],dtype='i4')
    selves=np.array([ids.get(q,-1) for q in keys],dtype='i4')
    with np.load(folder/('pool_'+tag+'.npz'),allow_pickle=False) as inp:
        saved,bm,bound=inp['docs'],inp['bm25'],inp['boundary']
        assert n==inp['corpus'] and np.array_equal(truth,inp['relevant']) and np.array_equal(selves,inp['self_id'])
    info=[];stats=[]
    for j in range(0,len(keys),64):
        batch=(queries[j:j+64]@docs).astype('f4').toarray()
        for i,v in enumerate(batch,j):
            if selves[i]>=0:v[selves[i]]=-np.inf
            cutoff=np.partition(v,-100)[-100]
            high=np.flatnonzero(v>cutoff)
            high=high[np.lexsort((high,-v[high]))]
            pool=np.concatenate((high,np.flatnonzero(v==cutoff)[:100-len(high)]))
            assert np.array_equal(saved[i],pool),(tag,i,'id')
            assert np.array_equal(bm[i],v[pool]),(tag,i,'scores')
            row=[]
            for k,d in enumerate(DEPTHS):
                th=v[pool[d-1]]
                g=np.count_nonzero(v>th)
                e=np.count_nonzero(v==th)
                assert g<d<=g+e and (g+e>d)==bool(bound[i,k])
                row.append((g,e))
            stats.append(row)
            if truth[i]!=-1 and truth[i]!=selves[i]:
                target=v[truth[i]]
                info.append((float(target),np.count_nonzero(v>target),np.count_nonzero(v==target)))
            else:info.append((-1.,-1,0))
    print(tag,'all identities, scores, boundary ties verified',len(keys)*100,flush=True)
    np.savez_compressed(dest/('index_'+tag+'.npz'),truth=np.asarray(info,dtype='f8'),cut=np.asarray(stats,dtype='i4'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--folder',type=Path,default=HERE)
    p.add_argument('--out',type=Path,default=Path.cwd())
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    a=p.parse_args()
    for task in a.tasks:generate(a.cache,a.folder,task,a.out)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main()
