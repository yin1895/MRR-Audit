"""The registered 36-batch supplementary replay. Keep the pinned test method intact.
Replace the subgraph store by controlled encoder outputs, computed at the root times
supplied by the actual public packing code. Do not infer historical leaderboard scores.
"""
from pathlib import Path
import sys,time,csv
from types import SimpleNamespace
import numpy as np
import torch
import pandas as pd
from bridge import Bridge
from trace import edges,candidates,test
from batching import intervals
from sthn_control import model,Histories
from real_baselines import Counts

class Quiet:
    def __init__(self,*a,**kw):pass
    def __getattr__(self,s):return lambda *a:None

class RecentHead:
    def __call__(self,inputs,m,z):
        # Only the destination score matters. The excluded source block has
        # exactly the size used in the public head.
        b=len(z)//(m+2)
        return None,z[b:],None

def invoke(ref,q,feats,head):
    df=pd.DataFrame(q,columns=['time','src','dst','label'])
    ref.ns.update(pre_compute_subgraphs=lambda *a,**kw:None,g=None,df=df,
                  args=SimpleNamespace(test_mask=np.ones(len(q),bool),batch_size=600),
                  get_inputs_for_ind=lambda *a:([],feats,0),tqdm=Quiet,node_feats=None,edge_feats=None)
    res=ref.ns['test'](None,None,head,None,'test')
    assert len(res[-1])==1
    return res[0]

@torch.inference_mode()
def run(root,name,device,seed=123,full=False):
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.20)
    ref=Bridge(root,name)
    a=edges(root,name);lo=test(a);neg=candidates(root,name,a)
    first=int(np.searchsorted(a[:,0],np.quantile(a[:,0],.7),side='right'))
    net=model(root,device)
    net.load_state_dict(torch.load(root/f'public-sthn-{name}-{seed}-2-0.pt',map_location=device,weights_only=True))
    net.eval()
    g=Histories(a,first,device,0)
    empty=net.base_model(g.eye[:0],g.eye.new_empty((0,)),1,g.offsets[:0])
    final=ref.ns['STHN_Interface'](None,dict(dim_in_time=0,dim_in_node=100,predict_class=1))
    final.edge_predictor.load_state_dict(net.edge_predictor.state_dict());final.eval()
    rec=Counts(a[:,2],a[:,0],int(a[:,1:3].max())+1)
    group=list(intervals(lo,len(a),600))
    sample=np.rint(np.linspace(0,len(group)-1,36)).astype(int)
    suffix='' if seed==123 else '_'+str(seed)
    checkpoint=root/f'assembly-progress-{name}-{seed}.csv'
    if full:
        sample=np.arange(len(group))
        prior=pd.read_csv('assembly_'+name+'.csv')
    tic=time.perf_counter();rows=[]
    done=set()
    if full and checkpoint.exists():
        tmp=pd.read_csv(checkpoint)
        rows=tmp.to_dict('records')
        done=set(int(x['batch']) for x in rows)
        assert len(done)==len(rows)
    for cnt,idx in enumerate(sample):
        if int(idx) in done:continue
        l,r=group[idx];q=a[l:r];k=neg[l-lo:r-lo]
        nodes,ts=ref.layout(q,k)
        when=ts.astype('i8')
        assert len(nodes)==len(when) and len(nodes)%22==0
        # Rounding up the last timestamp may move the packed key past the
        # node's time interval. Verify no first event of a neighbor key is hit.
        late=when>(int(a[-1,0])+1)
        if late.any():
            upper=int(when.max())-int(a[-1,0])-1+int(a[0,0])
            head=a[:np.searchsorted(a[:,0],upper)]
            assert not np.isin(nodes[late]+1,head[:,1:3]).any()
        x=rec.stats(nodes[:,None],when)[1]
        rr=invoke(ref,q,torch.from_numpy(x.astype('f8')),RecentHead())
        # Store at most 1 encoded batch on the host.
        z=torch.empty((len(nodes),100))
        for s in range(0,len(nodes),49152):
            nn=torch.as_tensor(nodes[s:s+49152],device=device,dtype=torch.long)
            tt=torch.as_tensor(when[s:s+49152],device=device,dtype=torch.long)
            feat,_=g.encode(net,nn,tt,empty)
            z[s:s+len(nn)]=feat.cpu()
        nnscore=invoke(ref,q,z,final)
        rows.append(dict(data=name,seed=seed,batch=idx,start=l,n=r-l,m=k.shape[1],
                         effective_B=len(nodes)//22,effective_m=ref.fixed_k,roots=len(nodes),
                         public_STHN=nnscore,public_recency=rr))
        if full:
            write_header=not checkpoint.exists()
            with checkpoint.open('a',newline='') as h:
                writer=csv.DictWriter(h,fieldnames=rows[-1]);
                if write_header:writer.writeheader()
                writer.writerow(rows[-1])
        if cnt%(200 if full and name=='github' else 20 if full else 10)==0:print(name,cnt,idx,nnscore,rr,round(time.perf_counter()-tic,1),flush=True)
    raw=pd.DataFrame(rows)
    s=pd.read_csv(f'sthn_{name}_{seed}_2_0_0.csv')
    b=pd.read_csv('baselines_'+name+'.csv')
    recent=b[b.score=='recency_online']
    j=raw.merge(s[['start','n','mrr','example_reducer']],on=['start','n'],validate='one_to_one')
    j=j.merge(recent[['start','n','correct','only_bad_reducer']],on=['start','n'],validate='one_to_one')
    assert len(j)==len(sample) and set(j.batch)==set(sample)
    j.rename(columns={'mrr':'correct_STHN','example_reducer':'reducer_STHN',
                      'correct':'correct_recency','only_bad_reducer':'reducer_recency'},inplace=True)
    if full:
        check=j.set_index('batch').loc[prior.batch]
        assert j.n.sum()==len(a)-lo
        for col in (['public_STHN','public_recency'] if seed==123 else ['public_recency']):
            np.testing.assert_allclose(check[col].values,prior[col].values,atol=2e-7,rtol=0)
    j.to_csv(('full_assembly_' if full else 'assembly_')+name+suffix+'.csv',index=False)
    print(name,len(j),j.n.sum(),j.iloc[:,-6:].mean().round(6).to_dict(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    seed=int(sys.argv[sys.argv.index('--seed')+1]) if '--seed' in sys.argv else 123
    if seed!=123 and '--full' not in sys.argv:raise ValueError('additional seeds use the full trace')
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],seed=seed,full='--full' in sys.argv)
