"""Post hoc paired query sensitivity, not an inferential or population guarantee."""
from pathlib import Path
import csv,sys
import numpy as np

TASKS=('stack','fiqa','scifact','arguana')

def data(folder,tag):
    scores=[]
    for digits in ('173','174'):
        path=folder/(('ir_tm' if tag=='stack' else 'ext_tm')+digits+'.npz')
        with np.load(path,allow_pickle=False) as f:
            if tag=='stack':
                names=list(f['names'])
                a=f['rr'][:,[names.index('mini'),names.index('BM25')],0]
            else:a=f[tag+'_rr'][:,:,0]
        scores.append(a[:,0].astype('f8')-a[:,1].astype('f8'))
    return np.stack(scores,axis=1)

def evaluate(tag,folder):
    seed=271828+TASKS.index(tag)
    rng=np.random.Generator(np.random.PCG64(seed))
    x=data(folder,tag)
    n=len(x)
    assert x.shape==(n,2)
    mu=x.mean(0)
    single=(x.sum(0)-x)/(n-1)
    sample=np.empty((10000,2))
    for i in range(0,len(sample),100):
        draw=rng.integers(n,size=(100,n))
        sample[i:i+100]=x[draw].mean(1)
    flip=lambda v:v[:,0]*v[:,1]<0
    large=lambda v:flip(v)&(np.min(abs(v),axis=1)>=.01)
    summary=dict(task=tag,n=n,seed=seed,resamples=len(sample),before=mu[0],after=mu[1],change=mu[1]-mu[0])
    for label,col in [('before',sample[:,0]),('after',sample[:,1]),('change',sample[:,1]-sample[:,0])]:
        a,b=np.quantile(col,[.025,.975],method='linear')
        summary[label+'_p025']=a;summary[label+'_p975']=b
    summary.update(bootstrap_flips=flip(sample).sum(),bootstrap_margin_flips=large(sample).sum(),
        leave_one_flips=flip(single).sum(),leave_one_margin_flips=large(single).sum(),
        leave_one_before_min=single[:,0].min(),leave_one_before_max=single[:,0].max(),
        leave_one_after_min=single[:,1].min(),leave_one_after_max=single[:,1].max())
    print(tag,'means',mu,'percentiles',*[round(summary[q+'_p'+s],6) for q in ['before','after','change']
          for s in ('025','975')],'flip draws',flip(sample).sum(),'leave 1',flip(single).sum(),large(single).sum())
    return summary

def run(folder,stack):
    tasks=TASKS if stack is not None else TASKS[1:]
    return [evaluate(tag,stack if tag=='stack' else folder) for tag in tasks]
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
    stack=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent
    rows=run(folder,stack)
    with open('external_sensitivity.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
