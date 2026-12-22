"""Re-evaluate fixed lexical scores at identified boundaries of verified releases."""
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace as NS
import operator,heapq,zipfile,csv,sys,ast,textwrap
import numpy as np
import torch
from torch import tensor
from ir_inputs import load_inputs,TASKS,SCORERS
from ties import describe

FIELDS=('first','last','uniform','mteb_old','mteb_old_rev','mteb_id','mteb_id_rev','mteb_rename','st_bi','st_cross','tm','tm_positive')
def output(name,rows):
    with open(name+'.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

class Released:
    def __init__(self,folder):
        def file(which,path):
            with zipfile.ZipFile(next(folder.glob(which+'-*.whl'))) as z:
                return z.read(path).decode('utf8')
        def select(source,names,builtins):
            tree=ast.parse(source)
            tree.body=[z for z in tree.body if isinstance(z,ast.FunctionDef) and z.name in names]
            assert len(tree.body)==len(names)
            ns=dict(builtins)
            import __future__
            exec(compile(tree,'<release>','exec',flags=__future__.annotations.compiler_flag),ns)
            return ns
        m='mteb/_evaluators/retrieval_metrics.py'
        self.old=select(file('mteb-2.18.7',m),['mrr'],dict(defaultdict=defaultdict))['mrr']
        rr=select(file('mteb-2.28.13','mteb/_ranking.py'),['rank_documents'],dict(operator=operator,heapq=heapq))
        self.new=select(file('mteb-2.28.13',m),['mrr','_top_hits_per_query'],
                        dict(defaultdict=defaultdict,rank_documents=rr['rank_documents']))['mrr']
        ck=select(file('torchmetrics','torchmetrics/utilities/checks.py'),
                  ['_check_retrieval_target_and_prediction_types','_check_retrieval_functional_inputs'],dict(torch=torch))
        self.tm=select(file('torchmetrics','torchmetrics/functional/retrieval/reciprocal_rank.py'),
                       ['retrieval_reciprocal_rank'],dict(torch=torch,tensor=tensor,
                        _check_retrieval_functional_inputs=ck['_check_retrieval_functional_inputs']))['retrieval_reciprocal_rank']
        def part(key,lo,hi):
            s=file('sentence_transformers',f'sentence_transformers/{key}/evaluation/reranking.py')
            block=textwrap.dedent('\n'.join(s.splitlines()[lo-1:hi]))
            assert 'argsort' in block and '1 / (rank + 1)' in block
            return compile(block,key,'exec')
        self.bi=part('sentence_transformer',277,287)
        self.cross=part('cross_encoder',313,319)
    def replay(self,s,ids,ks=(10,0),*,positive_scores=None):
        n=len(s)
        # Only the within-list string order is consumed by mrr. Equal-width
        # numeric labels preserve the published lexicographic order exactly.
        order=[str(int(x)).zfill(6) for x in ids]
        inverse=[str(n-1-int(x)).zfill(6) for x in ids]
        assert len(set(order))==n and len(set(inverse))==n
        keys=list(dict.fromkeys(k or n for k in ks))
        def mteb(method,idx,reverse=False):
            it=range(n-1,-1,-1) if reverse else range(n)
            x=method({'q':{idx[0]:1}},{'q':{idx[i]:float(s[i]) for i in it}},keys)
            return [x[f'MRR@{k or n}'][0] for k in ks]
        old=mteb(self.old,order);back=mteb(self.old,order,True)
        new=mteb(self.new,order);rev=mteb(self.new,order,True);flip=mteb(self.new,inverse)
        assert new==rev
        pred=torch.from_numpy(s.copy())
        labels=torch.zeros(n,dtype=torch.long);labels[0]=1
        # Change exactly the zero scores to a positive constant below any
        # other attained score, preserving all strict comparisons and ties.
        if positive_scores is None:
            assert not torch.any(pred<0)
            positive=pred.clone()
            assert not torch.any((pred>0)&(pred<=2.**-60))
            positive[pred==0]=2.**-60
        else:
            # Neural control with signed logits. The caller supplies positive
            # scores which preserve every strict comparison and every tie.
            positive=torch.from_numpy(positive_scores.copy())
            assert bool((positive>0).all())
            assert np.array_equal(np.unique(s,return_inverse=True)[1],
                                  np.unique(positive_scores,return_inverse=True)[1])
        d=describe(s)
        values=[]
        for j,k in enumerate(ks):
            aim=k or n
            r1=d.rank+int((d.peers&(ids>ids[0])).sum())
            r2=d.rank+int((d.peers&(ids<ids[0])).sum())
            rr=lambda z:1/z if z<=aim else 0.
            assert new[j]==rr(r1) and flip[j]==rr(r2)
            best,worst,mean=d.every(k)
            assert best==old[j] and worst==back[j]
            obj=NS(at_k=aim)
            b=dict(self=obj,torch=torch,pred_scores=pred,num_pos=1,num_neg=n-1,all_mrr_scores=[])
            exec(self.bi,b)
            c=dict(self=obj,np=np,y_pred=s.copy(),y_true=[1]+[0]*(n-1))
            exec(self.cross,c)
            a=float(self.tm(pred,labels,top_k=aim))
            u=float(self.tm(positive,labels,top_k=aim))
            assert (s[0]<=0 and a==0) or (s[0]>0 and a==u)
            outputs=[best,worst,mean,old[j],back[j],new[j],rev[j],flip[j],b['all_mrr_scores'][0],c['mrr'],a,u]
            assert all(worst-1e-7<=v<=best+1e-7 for v in outputs[:10]+outputs[11:])
            values.append(outputs)
        return values

def inputs(root,tag):
    with np.load(Path(root)/('ir_'+tag+'.npz'),allow_pickle=False) as z:
        ptr,scores,ordinal=z['indptr'],z['scores'],z['ordinal']
    assert len(ptr)==TASKS[tag][3]+1 and ptr[0]==0 and ptr[-1]==len(scores)==len(ordinal)
    assert min(np.diff(ptr))>=2 and scores.shape[1]==4 and scores.min()>=0 and scores.max()<=1
    for l,h in zip(ptr[:-1],ptr[1:]):
        assert np.array_equal(np.sort(ordinal[l:h]),np.arange(h-l))
        yield scores[l:h].T.copy(),ordinal[l:h]

def main(cache):
    torch.set_num_threads(2)
    rules=Released(load_inputs(cache,True))
    results=[]
    for tag in TASKS:
        all_values=[];features=[]
        for i,(x,ids) in enumerate(inputs('.',tag)):
            all_values.append([rules.replay(s,ids) for s in x])
            features.append([(describe(s).ties,int(s[0]==0)) for s in x])
            if i%500==0:print(tag,i,flush=True)
        z=np.array(all_values)
        a=np.array(features)
        np.savez_compressed(f'ir_replay_{tag}.npz',out=z,fields=np.array(FIELDS))
        for j,model in enumerate(SCORERS):
            for l,k in enumerate((10,0)):
                summary=dict(zip(FIELDS,z[:,j,l,:].mean(0)))
                results.append(dict(data=tag,model=model,cutoff=k,queries=len(z),
                            tied=int((a[:,j,0]>0).sum()),zero_target=int(a[:,j,1].sum()),
                            zero_changed=int((z[:,j,l,-2]!=z[:,j,l,-1]).sum()),**summary))
                if k:print(tag,model,*[round(float(v),5) for v in summary.values()],flush=True)
    output('ir_replay',results)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main(sys.argv[1])
