"""Execute the public GraphBolt / PyG prediction path on CPU.

Use DGL 2.4.0 th24 CPU, PyG 2.6.1 and torch 2.4.0+cpu. The native dataloader,
training step, layer-wise inference, scoring loop and metric expression come
from the pinned DGL example. GPU compilation is disabled. The original OGB
archive supplies the graph and splits. See README.md.
"""
import os
os.environ['DGLBACKEND']='pytorch'
os.environ['TORCH_COMPILE_DISABLE']='1'
from pathlib import Path
from types import SimpleNamespace
import hashlib,random,sys,time,csv,ast,textwrap,contextlib,argparse,gc,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from ir_versions import wheel
from citation_inputs import PVIEW,OTHER,SEEDS,STEPS,N,ensure,filehash
from bridge import select,quoted
import torch
import torch.nn.functional as F

def boot(cache):
    path=wheel(cache,'1.7.3')
    sys.path.insert(0,str(path))
    import dgl,torch_geometric,torchmetrics
    import dgl.graphbolt as gb
    from torch_geometric.nn import SAGEConv
    from torchmetrics.retrieval import RetrievalMRR
    assert str(path) in str(torchmetrics.__file__)
    assert torch.__version__=='2.4.0+cpu' and torch_geometric.__version__=='2.6.1' and dgl.__version__=='2.4.0'
    print('versions',torch.__version__,dgl.__version__,torch_geometric.__version__,torchmetrics.__version__)
    file=ensure(cache,PVIEW)
    txt=ensure(cache,OTHER).read_text(encoding='utf8')
    assert 'mrr = RetrievalMRR()' in txt and 'pred = model.predictor(h_src * h_dst).squeeze()' in txt
    assert 'return mrr(preds, labels, indexes=indexes)' in txt
    args=SimpleNamespace(device='cpu',feature_device='cpu',graph_device='cpu',
                   sample_mode='sample_neighbor',exclude_edges=True,neg_ratio=1,lr=.003,
                   overlap_feature_fetch=False,overlap_graph_fetch=False,num_workers=0,
                   train_batch_size=512,eval_batch_size=1024,fanout=[10,10,10])
    ns=dict(gb=gb,torch=torch,F=F,SAGEConv=SAGEConv,RetrievalMRR=RetrievalMRR,
            tqdm=lambda data,*a,**k:data,trange=lambda l,r,b,**k:range(l,r,b),args=args)
    select(file,['GraphSAGE','create_dataloader','train_step','compute_predictions','predictions_step'],ns)
    part=quoted(file,239,245)
    assert 'results.append(RetrievalMRR()(preds, labels, indexes))' in part
    ns['test_call']=compile(part,str(file),'exec')
    ns['optimizer']=compile(quoted(file,296,296),str(file),'exec')
    return ns
def seed_everything(ns,seed):
    import dgl
    torch.set_float32_matmul_precision('high')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);dgl.seed(seed);ns['gb'].seed(seed)

def inp(folder,key):
    p=folder/(key+'.npy')
    verify=json.loads((folder/'ready.json').read_text(encoding='utf8'))
    assert filehash(p)==verify[key]
    return torch.from_numpy(np.load(p,mmap_mode='c',allow_pickle=False))

def assemble(ns,root,fixture=False):
    gb=ns['gb']
    if fixture:
        n=2400;k=12
        ptr=torch.arange(0,(n+1)*k,k)
        adj=((torch.arange(n)[:,None]+torch.arange(1,k+1))%n).flatten()
        x=torch.randn(n,128)
        train=torch.stack((torch.arange(n).repeat_interleave(k),adj),dim=1)
        q=torch.arange(9)
        can=torch.arange(1,1002)[None,:]+q[:,None]
    else:
        n=N
        ptr,adj,x,train,q,can=[inp(root,k) for k in ('ptr','adj','features','train','queries','candidates')]
        assert x.shape==(N,128) and can.shape==(len(q),1001)
    graph=gb.fused_csc_sampling_graph(ptr,adj)
    store=gb.BasicFeatureStore({('node',None,'feat'):gb.TorchBasedFeature(x)})
    trainset=gb.ItemSet(train,names='seeds')
    nodeset=gb.ItemSet(torch.arange(n),names='seeds')
    return graph,store,trainset,nodeset,q,can,x

def network(ns,load=None):
    model=ns['GraphSAGE'](128,256,3)
    if load is not None:
        with np.load(load,allow_pickle=False) as f:
            model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
    return model

def save_model(path,model):
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    path.with_suffix('.tmp').replace(path)
def weights(folder,seed,step):return folder/f'fit_{seed}_{step}.npz'

def train(ns,data,root,seed,fixture=False):
    args=ns['args'];graph,feats,trainset,*_=data
    seed_everything(ns,seed)
    it=ns['create_dataloader'](graph,feats,trainset,args.train_batch_size,
                               args.fanout,'cpu',job='train')
    model=network(ns)
    state=dict(model=model)
    exec(ns['optimizer'],ns,state)
    optimizer=state['optimizer']
    step=0;losses=[];digest=hashlib.sha256();tic=time.monotonic()
    milestones=(2,) if fixture else STEPS
    model.train()
    for mb in it:
        assert len(mb.labels)==1024 and int(mb.labels.sum())==512
        digest.update(mb.seeds.numpy().tobytes())
        val,n=ns['train_step'](mb,optimizer,model)
        assert n==1024 and torch.isfinite(val)
        losses.append(float(val))
        step+=1
        if step<=3 or step%128==0:
            print(seed,step,'mean loss',np.mean(losses[-128:]),'elapsed',round(time.monotonic()-tic,3),flush=True)
        if step in milestones:
            save_model(weights(root,seed,step),model)
            np.savez_compressed(root/f'loss_{seed}_{step}.npz',loss=np.array(losses),
                                pairs_sha256=np.array(digest.hexdigest()))
            print('checkpoint',seed,step,flush=True)
        if step==max(milestones):break
    assert step==max(milestones)
    return model

def inner_cosine(x,q,can):
    out=torch.empty(can.shape)
    for i in range(0,len(q),256):
        k=q[i:i+256];ids=can[i:i+256]
        a=F.normalize(x[k],dim=1);b=F.normalize(x[ids],dim=2)
        out[i:i+256]=(1+(a[:,None]*b).sum(2).clamp(-1,1))*.5
    assert out.min()>=0 and out.max()<=1
    return out

def tags():
    return ['cosine']+[f's{seed}_{step}' for seed in SEEDS for step in STEPS]

@torch.inference_mode()
def score(ns,data,root,tag,model=None,fixture=False):
    graph,store,trainset,nodes,q,can,x=data
    base=time.monotonic()
    if tag=='cosine':
        y=inner_cosine(x,q,can);value=None
    else:
        args=ns['args']
        if model is None:
            seed,step=map(int,tag[1:].split('_'))
            seed_everything(ns,seed)
            model=network(ns,weights(root,seed,step))
        model.eval()
        iterator=ns['create_dataloader'](graph,store,nodes,args.eval_batch_size,[-1],'cpu',job='infer')
        emb=model.inference(graph,store,iterator,'cpu')
        assert emb.shape==(len(x),256) and torch.isfinite(emb).all()
        print(tag,'node embeddings',round(time.monotonic()-base,2),flush=True)
        labels=torch.zeros(can.shape,dtype=torch.long);labels[:,0]=1
        seeds=torch.stack([q[:,None].expand_as(can).reshape(-1),can.flatten()],dim=1)
        idx=torch.arange(len(q)).repeat_interleave(1001)
        split=ns['gb'].ItemSet((seeds,labels.flatten(),idx),names=('seeds','labels','indexes'))
        state=dict(node_emb=emb,split=split,model=model,results=[])
        exec(ns['test_call'],ns,state)
        y=state['preds'].view_as(can)
        value=float(state['results'][0])
        print(tag,'public expression',value,'elapsed',round(time.monotonic()-base,2),flush=True)
    assert torch.isfinite(y).all()
    if not fixture:
        path=root/(tag+'.npy')
        np.save(path,y.numpy())
        d=dict(tag=tag,query_count=len(y),pairs=y.numel(),source_call=value,
               sha256=filehash(path),min=float(y.min()),max=float(y.max()))
        (root/(tag+'.json')).write_text(json.dumps(d)+'\n',encoding='utf8')
    return y

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--stage',choices=['train','score','fixture'],required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,default=123)
    p.add_argument('--tag',choices=tags())
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    ns=boot(a.cache)
    root=a.cache/'ogb'
    if a.stage=='fixture':
        import tempfile
        with tempfile.TemporaryDirectory(dir=root) as td:
            seed_everything(ns,123)
            data=assemble(ns,root,True)
            model=train(ns,data,Path(td),123,True)
            z=network(ns,weights(Path(td),123,2))
            assert all(torch.equal(u,v) for u,v in zip(model.parameters(),z.parameters()))
            y=score(ns,data,Path(td),'fixture',z,True)
            print('fixture passed',tuple(y.shape),flush=True)
    else:
        data=assemble(ns,root)
        if a.stage=='train':train(ns,data,root,a.seed)
        else:
            if not a.tag:raise ValueError('supply --tag')
            score(ns,data,root,a.tag)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
