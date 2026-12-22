"""Rebuild deeper lexically retrieved pools, then infer on CPU only.

From followup/ run python depth.py --cache EXTERNAL --tasks fiqa --stage pool,
then --stage mini, tiny or dual. The directory for derived results is configurable.
All query/document text stays in the external cache. Ranking uses no relevance data.
"""
from pathlib import Path
import argparse
import hashlib
import sys
import json
import zipfile
import time
import os
from collections import Counter, defaultdict
import math
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from external import DATA, read
from ir_inputs import TOKEN
from ir_neural import fetch, predict

TASKS=tuple(DATA)+('quora',)
VIEWS=('mini','tiny','dual','bm25')
DEPTHS=(10,50,100)
QUORA='56aacd9dcc4d9c093b63f175afdda0e21cbc8442ecf6c717d09de7b358d77531'
SCHEMA='1'

def load(cache,task):
    if task!='quora':
        return read(cache,task)
    path=cache/'beir'/'quora.zip'
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        import requests
        resp=requests.get('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/quora.zip',
                          timeout=(40,300))
        resp.raise_for_status()
        if hashlib.sha256(resp.content).hexdigest()!=QUORA:raise ValueError('downloaded Quora checksum')
        path.write_bytes(resp.content)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=QUORA:raise ValueError('local Quora checksum')
    with zipfile.ZipFile(path) as z:
        def entries(stage):
            with z.open('quora/'+stage+'.jsonl') as f:
                for s in f:
                    x=json.loads(s)
                    yield str(x['_id']),((x.get('title') or '')+' '+x['text']).strip()
        docs=dict(entries('corpus'))
        questions=dict(entries('queries'))
        labels=defaultdict(dict)
        for s in z.read('quora/qrels/test.tsv').decode().splitlines()[1:]:
            q,d,val=s.split('\t')
            assert d not in labels[q] and int(val) in (0,1)
            labels[q][d]=int(val)
    assert len(labels)==10000 and set(labels)<=set(questions)
    gt={q:next(k for k,v in rel.items() if v) for q,rel in labels.items() if sum(rel.values())==1}
    keys=sorted(gt)
    print(task,'documents',len(docs),'queries',len(labels),len(gt),'absent',sum(g not in docs for g in gt.values()))
    return docs,keys,[questions[q] for q in keys],[gt[q] for q in keys]

def top(scores,k):
    """Equivalent to stable sorting descending float32 scores, document IDs pre-sorted."""
    cutoff=np.partition(scores,len(scores)-k)[-k]
    above=np.flatnonzero(scores>cutoff)
    above=above[np.argsort(-scores[above],kind='stable')]
    tied=np.flatnonzero(scores==cutoff)[:k-len(above)]
    ix=np.concatenate((above,tied))
    assert len(ix)==k and np.all(scores[ix]>=0)
    return ix

def search(docs,keys,qs):
    ids=sorted(docs)
    n=len(ids)
    lookup={d:i for i,d in enumerate(ids)}
    vocab=[sorted(set(TOKEN.findall(q.lower()))) for q in qs]
    needed={w for one in vocab for w in one}
    lengths=np.empty(n,dtype='f8')
    postings=defaultdict(list)
    for i,d in enumerate(ids):
        tokens=TOKEN.findall(docs[d].lower())
        lengths[i]=len(tokens)
        for w,c in Counter(tokens).items():
            if w in needed:postings[w].append((i,c))
    index={}
    bias=1.2*(.25+.75*lengths/lengths.mean())
    for w,hits in postings.items():
        pos,tf=np.asarray(hits).T
        df=len(pos)
        val=math.log(1+(n-df+.5)/(df+.5))*2.2*tf/(tf+bias[pos])
        index[w]=pos,val
    pool=[];score=[];ties=[]
    for j,(key,words) in enumerate(zip(keys,vocab)):
        a=np.zeros(n,dtype='f8')
        for w in words:
            if w in index:
                pos,val=index[w];a[pos]+=val
        if key in lookup:a[lookup[key]]=-1
        a=a.astype('f4')
        take=top(a,101)
        if j%211==0 or j+1==len(keys):
            assert np.array_equal(take,np.argsort(-a,kind='stable')[:101])
        pool.append(take[:100]);score.append(a[take[:100]])
        ties.append([int(a[take[d-1]]==a[take[d]]) for d in DEPTHS])
        if j%500==0:print('retrieved',j,len(keys),flush=True)
    return ids,np.array(pool,dtype='i4'),np.array(score,dtype='f4'),np.array(ties,dtype='i1')

def retrieve(cache,out,task):
    docs,keys,qs,gt=load(cache,task)
    ids,pool,score,tied=search(docs,keys,qs)
    ix={k:i for i,k in enumerate(ids)}
    truth=np.asarray([ix.get(g,-1) for g in gt],dtype='i4')
    query=np.asarray([ix.get(k,-1) for k in keys],dtype='i4')
    assert not np.any(pool==query[:,None])
    assert (np.diff(np.sort(pool,axis=1),axis=1)>0).all()
    assert (score[:,:-1]>=score[:,1:]).all() and np.isfinite(score).all()
    if task in DATA:
        with np.load(HERE.parent/('ext_'+task+'.npz'),allow_pickle=False) as f:
            assert np.array_equal(f['docs'],pool[:,:10])
            assert np.array_equal(f['scores'][:,:,1],score[:,:10])
            assert np.array_equal(f['cutoff_ties'],tied[:,0])
            assert np.array_equal(f['relevant'],truth) and np.array_equal(f['self_id'],query)
    print(task,'hits',[(d,int((pool[:,:d]==truth[:,None]).sum())) for d in DEPTHS],
          'ties',tied.sum(0))
    np.savez_compressed(out/('pool_'+task+'.npz'),docs=pool,bm25=score,relevant=truth,
                        self_id=query,boundary=tied,corpus=np.int64(len(docs)))

def run(cache,out,task,model):
    docs,keys,qs,gt=load(cache,task)
    ids=sorted(docs)
    with np.load(out/('pool_'+task+'.npz'),allow_pickle=False) as f:
        pool=f['docs']
        assert all((g not in docs and i==-1) or (i>=0 and ids[i]==g) for g,i in zip(gt,f['relevant']))
    p=fetch(cache,model)
    import onnxruntime as ort
    import tokenizers
    chunks=256 if task=='quora' else 64
    key=hashlib.sha256((SCHEMA+'|'+task+'|'+model+'|'+ort.__version__+'|'
             +tokenizers.__version__+'|'+str(chunks)).encode()+pool.tobytes()).hexdigest()
    tmp=cache/'depth-shards'/key
    tmp.mkdir(exist_ok=True,parents=True)
    xs=[];meta=[]
    t=time.perf_counter()
    for i in range(0,len(keys),chunks):
        end=min(i+chunks,len(keys))
        dest=tmp/(str(i)+'.npz')
        if not dest.exists():
            labels=[docs[ids[d]] for d in pool[i:end].ravel()]
            ptr=np.arange(0,len(labels)+1,100,dtype='i4')
            scores,stats=predict(p,model,qs[i:end],labels,ptr,block_size=32)
            buf=tmp/(str(i)+'.tmp.npz')
            np.savez(buf,raw=scores,stats=stats)
            buf.replace(dest)
        with np.load(dest,allow_pickle=False) as f:
            a=f['raw']; stats=f['stats']
            assert a.dtype==np.float32 and a.shape==(100*(end-i),) and np.isfinite(a).all()
            assert stats[0]==(100+int(model=='dual'))*(end-i)
            xs.append(a.reshape(end-i,100));meta.append(stats)
        print('complete',task,model,end,len(keys),round(time.perf_counter()-t,1),flush=True)
    x=np.vstack(xs)
    np.savez_compressed(out/('depth_'+task+'_'+model+'.npz'),raw=x,stats=np.stack(meta),
                        queries_per_chunk=np.int32(chunks))
    if model=='mini' and task in DATA:
        with np.load(HERE.parent/('ext_'+task+'.npz'),allow_pickle=False) as f:
            y=f['scores'][:,:,0]
        print('max old/new logit change on common ten',float(np.max(np.abs(x[:,:10]-y))))
    print('done',model,task,x.shape,np.stack(meta).sum(0)[[0,2]],flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',required=True,type=Path)
    ap.add_argument('--out',type=Path,default=Path.cwd())
    ap.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    ap.add_argument('--stage',choices=('pool',)+VIEWS[:-1],required=True)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for task in a.tasks:
        if a.stage=='pool':retrieve(a.cache,a.out,task)
        else:run(a.cache,a.out,task,a.stage)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
