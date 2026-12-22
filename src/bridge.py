"""Isolate the pinned stack from training and giant embedding caches. Preserve the
actual negative list construction, source pairing, tensor widths and final reducer."""
from pathlib import Path
from types import SimpleNamespace
from typing import Union
import ast,contextlib,io,textwrap,sys
import numpy as np
import torch
from torch import nn, Tensor
import pandas as pd
from sources import check

def select(path,names,ns):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    tree.body=[x for x in tree.body if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in names]
    assert len(tree.body)==len(names)
    exec(compile(tree,str(path),'exec'),ns)

def quoted(path,start,end):
    lines=path.read_text(encoding='utf-8').splitlines()
    return textwrap.dedent('\n'.join(lines[start-1:end]))

class Bridge:
    def __init__(self,root,name):
        self.name=name
        ns=dict(np=np,nn=nn,torch=torch,Union=Union,Tensor=Tensor,DATA_EVAL_METRIC_DICT={'thgl-'+name:'mrr'})
        self.ns=ns
        src=check(root)
        mod=src/'modules/sthn.py'
        ex=src/f'examples/linkproppred/thgl-{name}/sthn.py'
        select(src/'tgb/linkproppred/evaluate.py',['Evaluator'],ns)
        select(src/'tgb/linkproppred/thg_negative_sampler.py',['THGNegativeEdgeSampler'],ns)
        select(mod,['get_all_inds','EdgePredictor_per_node','STHN_Interface'],ns)
        select(ex,['test'],ns)
        self.evaluator=ns['Evaluator']('thgl-'+name)
        self.neg=ns['THGNegativeEdgeSampler'].__new__(ns['THGNegativeEdgeSampler'])
        self.get_all_inds=ns['get_all_inds']
        self.model=ns['STHN_Interface'](None,dict(dim_in_time=0,dim_in_node=1,predict_class=1))
        self.model.eval()
        ns.update(metric='mrr',evaluator=self.evaluator)
        # Execute the unmodified pre-computation and per-batch reducer statements.
        self.pack=compile(quoted(mod,391,399)+'\n'+quoted(mod,403,410),str(mod),'exec')
        self.reduce=compile(quoted(ex,314,319),str(ex),'exec')
        self.fixed_k=int(quoted(ex,296,296).split('=')[-1])
        assert self.fixed_k==20 and 'default=600' in quoted(ex,82,82)
    def wrap(self,pred):
        assert pred.ndim==2 and pred.shape[1]==1
        state=dict(pred=pred,perf_list=[])
        exec(self.reduce,self.ns,state)
        d=state['input_dict']
        return float(state['perf_list'][0]),d['y_pred_pos'].shape,d['y_pred_neg'].shape
    def aligned(self,pos,neg):
        assert len(pos)==len(neg) and neg.ndim==2
        return float(self.evaluator.eval(dict(y_pred_pos=pos,y_pred_neg=neg,eval_metric=['mrr']))['mrr'])
    def layout(self,queries,neg):
        q=pd.DataFrame(queries,columns=['time','src','dst','label'])
        self.neg.eval_set={'test':{(t,u,r):n for (t,u,v,r),n in zip(queries,neg)}}
        local=dict(negative_sampler=self.neg,rows=q,split_mode='test')
        exec(self.pack,self.ns,local)
        n=local['root_nodes']; t=local['ts']
        assert np.array_equal(n,np.r_[queries[:,1],queries[:,2],neg.ravel()])
        assert np.array_equal(t,np.tile(queries[:,0],neg.shape[1]+2).astype(np.float32))
        keep=self.get_all_inds(len(n),self.fixed_k)
        assert np.array_equal(keep,np.arange(len(keep)))
        return n[keep],t[keep]
    @torch.no_grad()
    def echo(self,x):
        """A one-channel head with nonnegative inputs. Linear weights implement
        s(source,destination) = source + 2 destination. All framework code is untouched."""
        hh=self.model.edge_predictor
        for p in hh.parameters():p.zero_()
        hh.src_fc.weight[0,0]=1
        hh.dst_fc.weight[0,0]=2
        hh.out_fc.weight[0,0]=1
        features=torch.tensor(x[:,None],dtype=torch.float32)
        _,pred,_=self.model([],self.fixed_k,features)
        return pred

def predict_flat(x,k):
    b=len(x)//(2+k)
    assert len(x)==b*(2+k)
    return np.tile(x[:b],k+1)+2*x[b:]

def test_stages(root,name,queries,neg,seed=18):
    """End-to-end the actual test function + actual edge head, excluding the encoder.
    Ensure a test slice stays in one global batch. Instrument one negative-major case."""
    bridge=Bridge(root,name)
    n,t=bridge.layout(queries,neg)
    rng=np.random.default_rng(seed)
    feats=rng.integers(1,1000,len(n)).astype('f4')
    y=bridge.echo(feats)
    assert np.array_equal(y.numpy().ravel(),predict_flat(feats,20))
    mrr,pos,negative=bridge.wrap(y)
    assert negative==(len(y)-1,1)
    # Exercise the original test() loop as a whole, using precomputed one-dimensional
    # features in place of a disk of cached subgraphs. No patches to score or reduce.
    df=pd.DataFrame(queries,columns=['time','src','dst','label'])
    class Quiet:
        def __init__(self,*a,**kw):pass
        def __getattr__(self,name):return lambda *a:None
    bridge.ns.update(pre_compute_subgraphs=lambda *a,**kw:None,
        args=SimpleNamespace(test_mask=np.ones(len(df),bool),batch_size=600),g=None,df=df,
        get_inputs_for_ind=lambda *a:([],torch.from_numpy(feats[:,None]),0),
        tqdm=Quiet,node_feats=None,edge_feats=None)
    result=bridge.ns['test'](None,None,bridge.model,None,'test')
    assert len(result[-1])==1 and abs(result[0]-mrr)<1e-9
    aligned=bridge.aligned(y.numpy()[:len(y)//21,0],y.numpy()[len(y)//21:,0].reshape(20,-1).T)
    print('actual test function',name,'B',len(df),'official m',neg.shape[1],
          'retained roots',len(n),'shapes',pos,negative,'mrr',mrr,'repacked only',aligned)
    return dict(data=name,queries=len(df),official_m=neg.shape[1],used_m=20,roots=len(n),
                logits=len(y),pos_shape=str(pos),neg_shape=str(negative),source_test=mrr,
                aligned_head_only=aligned)
if __name__=='__main__':
    from trace import edges,test,candidates
    root=Path(sys.argv[1])
    for name in sys.argv[2:]:
        a=edges(root,name)
        lo=test(a);neg=candidates(root,name,a)
        i=(-lo)%600
        for b in [1,2,32,600 if name=='github' else 60]:
            test_stages(root,name,a[lo+i:lo+i+b],neg[i:i+b])
