"""Frozen MS MARCO rerankers and sentence embeddings on the complete single-positive subset."""
from pathlib import Path
import hashlib,sys,time,os
import numpy as np
from ir_inputs import load_inputs,HERE
REPOS={
  "mini": [
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "233902d25c440f23af6f7d6e94d2946bac0bee0a"
  ],
  "tiny": [
    "cross-encoder/ms-marco-TinyBERT-L2-v2",
    "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"
  ],
  "dual": [
    "sentence-transformers/all-MiniLM-L6-v2",
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
  ]
}
NAMES=tuple(REPOS)
os.environ['TOKENIZERS_PARALLELISM']='false'

def fetch(folder,tag):
    p=folder/'neural'/tag
    p.mkdir(exist_ok=True,parents=True)
    repo,rev=REPOS[tag]
    for line in (HERE/'ir_neural.sha256').read_text().splitlines():
        h,rel=line.split()
        key,name=rel.split('/')
        if key!=tag:continue
        path=p/name
        if not path.exists():
            import requests
            f=('onnx/' if name.endswith('onnx') else '')+name
            url=f'https://huggingface.co/{repo}/resolve/{rev}/{f}'
            r=requests.get(url,timeout=240)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest()!=h:raise ValueError(rel)
            path.write_bytes(r.content)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=h:raise ValueError(rel)
    return p

def records(folder,base):
    import polars as pl
    def table(key):
        return pl.read_parquet(folder/('StackOverflowDupQuestions-'+key+'.parquet')).iter_rows()
    query=dict(table('queries'))
    docs={i:t for i,t,title in table('corpus') if title==''}
    rows=list(table('top_ranked'))
    rel={}
    for q,d,x in table('data'):rel.setdefault(q,{})[d]=x
    qs=[];ds=[];ind=[0];order=[]
    for q,ids in rows:
        assert set(ids)==set(rel[q]) and len(ids)==len(rel[q])
        if sum(rel[q].values())!=1 or len(ids)<2:continue
        assert rel[q][ids[0]]==1
        qs.append(query[q]);ds.extend(docs[i] for i in ids)
        ind.append(len(ds))
        idx={i:k for k,i in enumerate(sorted(ids))}
        order.extend(idx[i] for i in ids)
    assert (len(qs),len(ds))==(2577,77075)
    with np.load(Path(base)/'ir_stack.npz',allow_pickle=False) as f:
        assert np.array_equal(ind,f['indptr']) and np.array_equal(order,f['ordinal'])
    return qs,ds,np.asarray(ind,dtype='i4')

def predict(p,tag,qs,ds,ptr,block_size=128):
    from tokenizers import Tokenizer
    import onnxruntime as ort
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=4
    cfg.inter_op_num_threads=1
    cfg.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    session=ort.InferenceSession(str(p/'model.onnx'),sess_options=cfg,providers=['CPUExecutionProvider'])
    names=[i.name for i in session.get_inputs()]
    assert set(names)=={'input_ids','attention_mask','token_type_ids'}
    dual=tag=='dual'
    print('Input',tag,names,[o.name for o in session.get_outputs()],flush=True)
    tokenizer=Tokenizer.from_file(str(p/'tokenizer.json'))
    tokenizer.no_padding();tokenizer.no_truncation()
    if dual:
        seq=qs+ds
    else:
        seq=[(q,ds[j]) for q,l,h in zip(qs,ptr,ptr[1:]) for j in range(l,h)]
    enc=tokenizer.encode_batch(seq)
    maximum=256 if dual else 512
    length=np.array([len(e.ids) for e in enc],dtype='i4')
    stats=(len(enc),int(length.max()),int((length>maximum).sum()))
    if stats[-1]:
        tokenizer.enable_truncation(max_length=maximum)
        enc=tokenizer.encode_batch(seq)
    print('Tokens',tag,'n,max,truncated',*stats,flush=True)
    ix=np.argsort(length,kind='stable')
    t=time.perf_counter()
    results=[]
    for i in range(0,len(ix),block_size):
        block=[enc[j] for j in ix[i:i+block_size]]
        m=max(len(e.ids) for e in block)
        for e in block:e.pad(m,direction='right',pad_id=0,pad_type_id=0,pad_token='[PAD]')
        x={k:np.array([getattr(e,s) for e in block],dtype='i8') for k,s in
           [('input_ids','ids'),('token_type_ids','type_ids'),('attention_mask','attention_mask')]}
        v=session.run(None,x)[0]
        if dual:
            assert v.shape==(len(block),m,384)
            w=x['attention_mask'][:,:,None].astype('f4')
            v=(v*w).sum(1)/w.sum(1)
            v=v/np.linalg.norm(v,axis=1,keepdims=True)
        else:
            assert v.shape==(len(block),1)
        results.append(v)
        if i%(64*block_size)==0 or i==1024:print(tag,i,m,round(time.perf_counter()-t,1),flush=True)
    mat=np.concatenate(results,axis=0)[np.argsort(ix)]
    if dual:
        q=mat[:len(qs)];d=mat[len(qs):]
        assert np.allclose(np.linalg.norm(mat,axis=1),1.,atol=1e-6)
        raw=(np.repeat(q,np.diff(ptr),axis=0)*d).sum(1)
    else:raw=mat[:,0]
    assert raw.dtype==np.float32 and np.isfinite(raw).all() and len(raw)==len(ds)
    print('Done',tag,round(time.perf_counter()-t,1),'seconds',flush=True)
    return raw,np.array(stats,dtype='i4')

def run(cache,base,tags):
    folder=load_inputs(cache)
    qs,ds,ptr=records(folder,base)
    for tag in tags:
        p=fetch(folder,tag)
        x,stats=predict(p,tag,qs,ds,ptr)
        np.savez_compressed(f'ir_neural_{tag}.npz',raw=x,token_stats=stats,indptr=ptr)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else '.',sys.argv[3:] or NAMES)
