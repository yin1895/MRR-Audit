"""A prospective BEIR transfer check for the raw-logit integration in README.md."""
from pathlib import Path
from collections import Counter,defaultdict
import json,zipfile,hashlib,sys,math
import numpy as np
from ir_inputs import TOKEN
from ir_neural import fetch,predict

DATA={
 'fiqa':('32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02',57638,648,220,0),
 'scifact':('536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165',5183,300,277,0),
 'arguana':('cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b',8674,1406,1406,5)}

def read(folder,name):
    pin,n,q0,q1,missing=DATA[name]
    d=folder/'beir'
    d.mkdir(exist_ok=True,parents=True)
    p=d/(name+'.zip')
    if not p.exists():
        import requests
        response=requests.get('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/'+name+'.zip',timeout=180)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest()!=pin:raise ValueError('download digest: '+name)
        p.write_bytes(response.content)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=pin:raise ValueError('local digest: '+name)
    with zipfile.ZipFile(p) as z:
        def rows(field):
            with z.open(name+'/'+field+'.jsonl') as f:
                for line in f:yield json.loads(line)
        docs={}
        for v in rows('corpus'):
            key=str(v['_id']);assert key not in docs
            docs[key]=((v.get('title') or '')+' '+v['text']).strip()
        questions={str(v['_id']):v['text'] for v in rows('queries')}
        labels=defaultdict(dict)
        for line in z.read(name+'/qrels/test.tsv').decode('utf8').splitlines()[1:]:
            u,v,w=line.split('\t')
            assert v not in labels[u] and int(w)==1
            labels[u][v]=1
    assert len(docs)==n and len(labels)==q0 and set(labels).issubset(questions)
    gt={a:next(iter(b)) for a,b in labels.items() if len(b)==1}
    assert len(gt)==q1 and sum(b not in docs for b in gt.values())==missing
    assert all(a!=b for a,b in gt.items())
    keys=sorted(gt)
    return docs,keys,[questions[k] for k in keys],[gt[k] for k in keys]

def retrieve(docs,keys,qs):
    """Only texts and IDs enter this function. No relevance judgments are passed in."""
    ids=sorted(docs);n=len(ids)
    lookup={k:j for j,k in enumerate(ids)}
    vocab=[sorted(set(TOKEN.findall(s.lower()))) for s in qs]
    needed={w for one in vocab for w in one}
    posting=defaultdict(list);length=np.empty(n,dtype='f8')
    for i,k in enumerate(ids):
        terms=TOKEN.findall(docs[k].lower());length[i]=len(terms)
        for w,c in Counter(terms).items():
            if w in needed:posting[w].append((i,c))
    bias=1.2*(.25+.75*length/length.mean())
    index={}
    for w,items in posting.items():
        pos,tf=np.asarray(items).T
        df=len(pos)
        val=math.log(1+(n-df+.5)/(df+.5))*2.2*tf/(tf+bias[pos])
        index[w]=pos,val
    pool=[];score=[];boundary=[]
    for q,words in zip(keys,vocab):
        a=np.zeros(n,dtype='f8')
        for w in words:
            if w in index:
                p,f=index[w];a[p]+=f
        if q in lookup:a[lookup[q]]=-1.
        v=a.astype('f4')
        order=np.argsort(-v,kind='stable')[:11]
        assert np.all(v[order]>=0)
        pick=order[:10];pool.append(pick);score.append(v[pick])
        boundary.append(int(v[order[9]]==v[order[10]]))
    pool=np.array(pool,dtype='i4')
    return ids,pool,np.array(score,dtype='f4'),np.array(boundary,dtype='i1')

def process(folder,name):
    docs,keys,qs,relevant=read(folder,name)
    ids,pool,scores,bound=retrieve(docs,keys,qs)
    doc_index={k:i for i,k in enumerate(ids)}
    truth=np.array([doc_index.get(g,-1) for g in relevant],dtype='i4')
    query_doc=np.array([doc_index.get(q,-1) for q in keys],dtype='i4')
    assert not np.any(query_doc[:,None]==pool)
    assert np.all((pool==truth[:,None]).sum(1)<=1)
    print(name,len(keys),'queries',len(docs),'documents','retrieved',np.sum(pool==truth[:,None]),'cutoff ties',bound.sum(),flush=True)
    path=fetch(folder,'mini')
    ds=[docs[ids[i]] for i in pool.ravel()]
    ptr=np.arange(0,len(ds)+1,10,dtype='i4')
    # Same ONNX model, smaller batches to bound memory for long documents.
    raw,stats=predict(path,'mini',qs,ds,ptr,block_size=32)
    x=np.stack([raw.reshape(len(keys),10),scores],axis=-1)
    assert np.isfinite(x).all()
    np.savez_compressed('ext_'+name+'.npz',scores=x,docs=pool,relevant=truth,self_id=query_doc,
                        cutoff_ties=bound,token_stats=stats)
    print('Saved',name,x.shape,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    for key in sys.argv[2:] or DATA:process(Path(sys.argv[1])/'extra',key)
