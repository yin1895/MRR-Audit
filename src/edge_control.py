"""Use the public default EdgeBank test loop, predictor and evaluator on all test rows.
For unlimited memory, replaying pre-test positives once gives exactly the same table
as separate training and validation passes. The test loop updates by whole timestamps.
"""
from pathlib import Path
import numpy as np
import sys,time,warnings,csv
from bridge import Bridge,select
from edge_sources import source
from trace import edges,test,candidates
from batching import intervals

def run(root,name,validation=None,output=None):
    ref=Bridge(root,name)
    path=source(root)
    code=path/('egh.py' if name=='github' else 'esw.py')
    assert "default='unlimited'" in code.read_text() and "default=200)" in code.read_text()
    if validation is None:
        a=edges(root,name);lo=test(a);hi=len(a)
        z=candidates(root,name,a)
        split='test'
        if output is None:output='public_edgebank_'+name+'.csv'
    else:
        a,z,lo,hi=validation
        assert hi==test(a) and hi-lo==len(z) and output
        split='val'
    t,u,v,r=a.T
    tic=time.perf_counter()
    class Stream:
        pos=0
        def query_batch(self,src,dst,ts,kind,split_mode):
            start=self.pos
            self.pos+=len(src)
            # Supply only the official keys used in this timestamp. The query
            # implementation is unchanged. Check alignment with the test sequence.
            if validation is not None or start%10000==0:
                assert np.array_equal(a[lo+start:lo+self.pos],np.column_stack((ts,src,dst,kind)))
            ref.neg.eval_set={split_mode:{key:n for key,n in zip(zip(ts,src,kind),z[start:self.pos])}}
            return ref.neg.query_batch(src,dst,ts,kind,split_mode)
    pair=Stream()
    logs=np.empty(len(z),'f4')
    class Capture:
        row=0
        def eval(self,d):
            v=ref.evaluator.eval(d)
            logs[self.row]=v['mrr']
            self.row+=1
            if self.row in (1,10000) or self.row%100000==0:
                print(name,self.row,len(z),round(time.perf_counter()-tic,1),flush=True)
            return v
    met=Capture()
    ns=dict(np=np,warnings=warnings,print=lambda *x:None,tqdm=lambda x:x,
            BATCH_SIZE=200,evaluator=met,metric='mrr')
    select(path/'epred.py',['EdgeBankPredictor'],ns)
    select(code,['make_batches','test'],ns)
    ns['edgebank']=ns['EdgeBankPredictor'](u[:lo],v[:lo],t[:lo],memory_mode='unlimited')
    data=dict(sources=u,destinations=v,timestamps=t,edge_type=r)
    native,hits=ns['test'](data,slice(lo,hi),pair,split)
    assert pair.pos==met.row==len(z) and np.isfinite(logs).all()
    assert abs(float(logs.mean(dtype='f8'))-native)<2e-6
    # Verify every per-query answer lies on the legal grid of binary history scores.
    m=z.shape[1]
    count=np.arange(m+1)
    grid=np.unique(np.r_[2./(2+count),2./(2+m+count)].astype('f4'))
    assert np.isin(logs,grid).all()
    with open(output,'w',newline='') as f:
        out=csv.writer(f);out.writerow(['start','n','mrr','native_split_mrr','native_split_hits10'])
        for l,h in intervals(lo,hi,600):
            out.writerow([l,h-l,float(logs[l-lo:h-lo].mean(dtype='f8')),native,hits])
    print('EdgeBank',name,len(logs),native,logs.mean(dtype='f8'),hits,flush=True)
    return logs
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
