"""Prepare Citation2 from the Stanford archive and pin the example sources.

Use the modern CPU environment for data preparation. The GraphBolt environment
reads only numeric .npy arrays, the pinned example and package source.
"""
import argparse,csv,gzip,hashlib,io,json,os
from pathlib import Path
from zipfile import ZipFile
import numpy as np

REV='3d16000b4170fa741ed9e9667f22ba84d3493026'
PVIEW='examples/graphbolt/pyg/link_prediction.py'
OTHER='examples/graphbolt/link_prediction.py'
ZIP='citation-v2.zip'
LINK='https://snap.stanford.edu/ogb/data/linkproppred/'+ZIP
PINS={PVIEW:'488dc365f718a007c5f57025d34d9e64a494c10ec1bcc576874f9232987a0784',
      OTHER:'46ad361b87944bfdf435d643d162c25eb5ec382ca1c77b26775f8cdf59ee6a91',
      ZIP:'f8502b935ea8f0a7bea5eb130991ca337cd26cad7f231cc9f5546fe076f4be53'}
N=2927963
SEEDS=(123,124,125)
STEPS=(512,4096)

def filehash(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def ensure(cache,key):
    import requests
    path=cache/'ogb'/key
    if not path.exists():
        url=LINK if key==ZIP else f'https://raw.githubusercontent.com/dmlc/dgl/{REV}/{key}'
        path.parent.mkdir(parents=True,exist_ok=True)
        stage=path.with_suffix(path.suffix+'.download')
        with requests.get(url,stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            with stage.open('wb') as f:
                for piece in r.iter_content(2**20):f.write(piece)
        if filehash(stage)!=PINS[key]:raise ValueError(key+' download checksum')
        stage.replace(path)
    if filehash(path)!=PINS[key]:raise ValueError(key+' local checksum')
    return path

def read_split(z,split):
    import torch
    from numpy._core.multiarray import _reconstruct
    # These releases contain NumPy int64 arrays serialized by an older torch.save.
    valid=[(_reconstruct,'numpy.core.multiarray._reconstruct'),np.ndarray,np.dtype,type(np.dtype('i8'))]
    with torch.serialization.safe_globals(valid):
        data=torch.load(io.BytesIO(z.read(f'citation-v2/split/time/{split}.pt')),
                        weights_only=True,map_location='cpu')
    assert set(data)==({'source_node','target_node'}|({'target_node_neg'} if split!='train' else set()))
    n=len(data['source_node'])
    for name,x in data.items():
        assert isinstance(x,np.ndarray) and x.dtype==np.int64 and x.min()>=0 and x.max()<N
        assert x.shape==((n,1000) if name=='target_node_neg' else (n,))
    assert (data['source_node']!=data['target_node']).all()
    print(split,n,flush=True)
    return data

def prepare(cache):
    import pandas as pd
    from scipy.sparse import csr_matrix
    root=cache/'ogb'
    for key in [PVIEW,OTHER]:ensure(cache,key)
    path=ensure(cache,ZIP)
    with ZipFile(path) as z:
        train=read_split(z,'train')
        edges=np.column_stack((train['source_node'],train['target_node']))
        del train
        print('training pairs',edges.shape,flush=True)
        with z.open('citation-v2/raw/edge.csv.gz') as g:
            raw=pd.read_csv(g,compression='gzip',header=None,dtype='i8').to_numpy()
        assert raw.shape==edges.shape
        codes=lambda a:a[:,0]*N+a[:,1]
        if not np.array_equal(edges,raw):assert np.array_equal(np.sort(codes(edges)),np.sort(codes(raw)))
        del raw
        graph=csr_matrix((np.ones(len(edges),dtype=bool),tuple(edges.T)),shape=(N,N))
        graph=graph.maximum(graph.T).tocsr()
        graph.sort_indices();graph.sum_duplicates()
        assert graph.has_canonical_format and graph.sum()==graph.nnz
        np.save(root/'ptr.npy',graph.indptr.astype('i8'))
        np.save(root/'adj.npy',graph.indices.astype('i8'))
        np.save(root/'train.npy',edges)
        print('symmetric arcs',graph.nnz,flush=True)
        ntrain=len(edges);del edges
        sizes=[]
        for name in ['valid','test']:
            split=read_split(z,name)
            sizes.append(len(split['source_node']))
            if name=='test':
                s,t,w=(split[k] for k in ('source_node','target_node','target_node_neg'))
                # Read each CSC/CSR segment without relying on SciPy's writable broadcast views.
                overlap=sum(int(v in graph.indices[graph.indptr[u]:graph.indptr[u+1]])
                            for u,v in zip(s,t,strict=True))
                print('test unique sources',len(np.unique(s)),'reverse overlap',overlap)
                assert not (t[:,None]==w).any()
                np.save(root/'queries.npy',s)
                np.save(root/'candidates.npy',np.column_stack((t,w)))
                del s,t,w
            del split
        assert sizes[0]==sizes[1] and ntrain+sum(sizes)==30561187
        del graph
        x=np.lib.format.open_memmap(root/'features.npy',mode='w+',dtype='f4',shape=(N,128))
        offset=0
        with z.open('citation-v2/raw/node-feat.csv.gz') as g:
            for chunk in pd.read_csv(g,header=None,compression='gzip',chunksize=32768):
                assert chunk.shape[1]==128
                x[offset:offset+len(chunk)]=chunk.to_numpy().astype('f4')
                offset+=len(chunk)
        assert offset==N and np.isfinite(x).all()
        x.flush();del x
    files={item:filehash(root/(item+'.npy')) for item in ['ptr','adj','features','train','queries','candidates']}
    print('inputs',files,flush=True)
    (root/'ready.json').write_text(json.dumps(files,indent=2)+'\n',encoding='utf8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args()
    prepare(a.cache)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
