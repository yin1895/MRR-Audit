"""What did two early source snapshots in the board-linked repository compute?

This is a regression at the input to the head. It does not reconstruct a submitted
run. Call with an external source cache and a new output CSV in the CPU environment.
"""
from pathlib import Path
import csv,hashlib,sys
from typing import Union
from types import SimpleNamespace
import pandas as pd
import numpy as np
import torch
from torch import nn, Tensor
from bridge import select,quoted

SNAPSHOTS=('06b665887fd6b11d2a15835203ecaba81819d53a','cb952d7f3173b3214dc6435b570b232de6c8c91b')
CALLER='examples/linkproppred/thgl-software/sthn.py'
EVAL='tgb/linkproppred/evaluate.py'
MODEL='tgb_modules/sthn.py'
PINS={
    CALLER:'30b23c21ce6d3a8338d778940cac70062289b774f25ae493ca6cdfbdda4d7970',
    EVAL:'34e74d84efb7a3c38d2b37607ee61a2c28a198cc580e590fb7ee273c0145df97',
    MODEL:'f6c25edab78083badf2953973afdfed4e7dc786555ea46e06e3c815f05be8b17',
    'sampler_core.cpp':'bd5430bdfcbd8fb8c6807d5592916e663b7cebafed95891b4f4303a4162dff3c'
}

def read(root,rev):
    import requests
    base=root/rev
    for f,h in PINS.items():
        dest=base/f
        if not dest.exists():
            response=requests.get(f'https://raw.githubusercontent.com/JuliaGast/TGB2/{rev}/{f}',timeout=40)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest()!=h:raise ValueError(f)
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(response.content)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=h:raise ValueError(dest)
    return base

@torch.no_grad()
def run(root,rev):
    base=read(root,rev)
    ns=dict(nn=nn,Tensor=Tensor,torch=torch,Union=Union,np=np,metric='mrr',
            DATA_EVAL_METRIC_DICT={'thgl-software':'mrr'})
    select(base/MODEL,['get_all_inds','STHN_Interface','EdgePredictor_per_node'],ns)
    select(base/EVAL,['Evaluator'],ns)
    ev=ns['Evaluator']('thgl-software')
    ns['evaluator']=ev
    code=compile(quoted(base/CALLER,314,319),str(base/CALLER),'exec')
    width=int(quoted(base/CALLER,296,296).split('=')[-1])
    assert width==20 and 'default=600' in quoted(base/CALLER,82,82)
    # Inject scalar features. Controlled weights either copy the destination
    # or add the source to it. ReLU is the identity on these inputs.
    head=ns['STHN_Interface'](None,dict(dim_in_time=0,dim_in_node=1,predict_class=1)).eval()
    for p in head.parameters():p.zero_()
    head.edge_predictor.dst_fc.weight[0,0]=1
    head.edge_predictor.out_fc.weight[0,0]=1
    def stage(x,w):
        i=ns['get_all_inds'](len(x),w);b=len(i)//(w+2)
        assert np.array_equal(i,np.arange(len(i))) and len(x)-len(i)<w+2
        _,pred,_=head(None,w,x[:len(i)])
        assert pred.shape==(b*(w+1),1)
        h=x[:b].repeat(w+1,1) if include_source else 0
        assert torch.equal(pred,x[b:len(i)]+h)
        state=dict(pred=pred,perf_list=[])
        exec(code,ns,state)
        d=state['input_dict']
        assert d['y_pred_pos'].size==1 and d['y_pred_neg'].shape==(len(pred)-1,1)
        values=pred.numpy().ravel()
        expected=1-(np.count_nonzero(values[1:]>values[0])/2+np.count_nonzero(values[1:]==values[0])/3)/(len(pred)-1)
        result=float(state['perf_list'][0])
        assert abs(result-expected)<5e-7
        return result,b,len(x)-len(i),pred
    packing=compile(quoted(base/MODEL,391,399)+'\n'+quoted(base/MODEL,403,410),str(base/MODEL),'exec')
    for B,m in ((11,20),(11,41),(11,42),(11,1000),(600,1000)):
        # Distinct occurrence labels. The negative sampler returns the specified lists.
        q=np.arange(B)
        batch=pd.DataFrame(dict(src=q,dst=B+q,time=q+13,label=q*0))
        neg=np.arange(B*m).reshape(B,m)+2*B
        supply=SimpleNamespace(query_batch=lambda *args,**kwargs:list(neg))
        state=dict(rows=batch,negative_sampler=supply,split_mode='test')
        exec(packing,ns,state)
        roots=state['root_nodes']
        assert np.array_equal(roots,np.arange(B*(m+2)))
        for include_source in (False,True):
            head.edge_predictor.src_fc.weight[0,0]=float(include_source)
            values={}
            for pattern,a in [('tie',1),('win',2),('loss',0)]:
                x=torch.from_numpy(np.where((roots>=B)&(roots<2*B),a,1).astype('f4')[:,None])
                raw,apparent,dropped,score=stage(x,width)
                values[pattern]=raw
                excluded=apparent>=2*B
                assert excluded==(m>=2*width+2)
                n=int(torch.count_nonzero(score!=(1+int(include_source))))
                if pattern!='tie' and excluded:
                    assert n==int(include_source)*B*(width+1)
                fixed,rows,rest,pred=stage(x,m)
                assert rows==B and not rest
                s=pred.numpy().reshape(m+1,B).T
                z=float(ev.eval(dict(y_pred_pos=s[:,0],y_pred_neg=s[:,1:],eval_metric=['mrr']))['mrr'])
                assert abs(z-{'tie':2/(2+m),'win':1.,'loss':1/(1+m)}[pattern])<5e-7
                if pattern=='tie':assert abs(raw-2/3)<5e-7 and abs(fixed-2/3)<5e-7
                yield dict(revision=rev,B=B,m=m,head='sum' if include_source else 'destination',
                           pattern=pattern,script_width=width,apparent=apparent,dropped=dropped,
                           excluded=excluded,changed_logits=n,script=raw,width_corrected=fixed,aligned=z)
            if excluded and include_source:assert values['loss']>values['tie']>values['win']
            if excluded and not include_source:assert len(set(values.values()))==1

def main(cache,out):
    if out.exists():raise FileExistsError(out)
    torch.set_num_threads(2)
    records=[list(run(cache,rev)) for rev in SNAPSHOTS]
    assert len(records[0])==30 and all({**a,'revision':b['revision']}==b for a,b in zip(*records))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0][0]))
        w.writeheader()
        for rows in records:w.writerows(rows)
    print('Two snapshots, thirty matched readouts per path')
    for r in records[0]:
        if r['B']==600:print(r['head'],r['pattern'],r['script'],r['aligned'],r['changed_logits'])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main(Path(sys.argv[1]),Path(sys.argv[2]))
