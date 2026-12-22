"""Exact checks, fixed-code collision and CPU cost of relative-resolution tests.

One call to a recount reads one supplied score matrix. All black-box timings
include construction and reference answers. Each tier addresses a different
question. Timings are descriptive and depend on the host.
"""
from pathlib import Path
from fractions import Fraction as Q
import time,sys,argparse,csv
import numpy as np
import relative as rel
import robust,separation
from sources import check
from bridge import quoted,Bridge

B=600
M=1000
BASE=20261222
FIXED=20261221+101
GAMMA=rel.tree_gamma(B)
EPS=Q(1,2_000_000)
D=rel.design(B,M,GAMMA,window=(430,500))
E=rel.design(B,M,Q(32,2**24-32),window=(143,175),parts=3)
A=rel.design(B,M,GAMMA)
def write(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def word_seed(seed):
    return np.random.default_rng(seed).permuted(np.broadcast_to(np.arange(M),(B,M)),axis=1)

def circuit():
    code=separation.separating()
    # {0,1} + {2,3} = {0,2} + {1,3}. These are four distinct columns.
    witness=[51,53,101,102]
    assert [np.flatnonzero(code[:,k]).tolist() for k in witness]==[[0,1],[2,3],[0,2],[1,3]]
    J=np.argsort(word_seed(FIXED)[0])[witness]
    return J

def patterns():
    from smoke import probes
    for tag,x,y in probes(B,M):
        yield tag,x,Q(2,2+M) if tag=='tie' else Q(1,1+M) if tag=='loss' else Q(y)
def code50(seed=FIXED):
    for i,mask in enumerate(separation.cases(B,M,True,seed)):
        x=np.zeros((B,M+1),dtype='f4')
        x[:,1:]=2*mask.astype('f4')-1
        assert np.all(mask.sum(1)==mask[0].sum())
        yield f'code-{i}',x,Q(1,int(mask[0].sum())+1)

def exact(x):
    c=(x[:,1:]>x[:,:1]).sum(1)+(x[:,1:]>=x[:,:1]).sum(1)
    hist=np.bincount(c)
    return sum(Q(2*int(v),2+i) for i,v in enumerate(hist) if v)/len(c)

def fault(x):
    y=x.copy()
    a,b,c,d=circuit_indices
    y[0,[1+a,1+b]]=x[0,[1+c,1+d]]
    return y
circuit_indices=circuit()

class Arithmetic:
    def __init__(self,cache):
        f=check(cache)/'tgb/linkproppred/evaluate.py'
        self.calc=compile(quoted(f,106,111),str(f),'exec')
        self.public=Bridge(cache,'software')
    def tree(self,x):
        v=dict(y_pred_pos=x[:,0],y_pred_neg=x[:,1:],k_value=10,np=np)
        exec(self.calc,v)
        r=v['mrr_list']
        assert r.dtype==np.float32 and r.shape==(B,)
        return rel.tree_mean(r)
    def stock(self,x):return self.public.aligned(x[:,0],x[:,1:])

def check_collision(evaluator):
    witness=np.full((B,M+1),-1,dtype='f4');witness[:,0]=0
    witness[0,circuit_indices[0]+1]=1
    assert exact(fault(witness))-exact(witness)==Q(1,2*B)
    rows=[]
    for tag,seq in [('smoke',patterns()),('fixed50',code50()),('fresh50',code50(BASE)),
                    ('absolute',robust.gen(B,M,EPS,20,BASE)),('relative',rel.probes(D,BASE)),
                    ('split_relative',rel.probes(E,BASE)),('witness',[('witness',witness,exact(witness))])]:
        different=detected=0
        first=0;peak=0.;err=0.
        for i,(name,x,y) in enumerate(seq,1):
            x=x.astype('f4',copy=False);z=fault(x)
            assert y==exact(x)
            same=exact(z)==y
            different+=int(not same)
            tree=evaluator.tree if tag!='split_relative' else evaluator.stock
            tol=(EPS if tag=='absolute' else (E.gamma if tag=='split_relative' else D.gamma)*y)
            v=Q(float(tree(x)));w=Q(float(tree(z)))
            err=max(err,float(abs(v-y)/y))
            assert abs(v-y)<=tol
            peak=max(peak,float(abs(w-y)/y))
            if abs(w-y)>tol:
                if not first:first=i
                detected+=1
        if tag in ('smoke','fixed50'):assert not detected and not different
        if tag in ('relative','split_relative','witness'):assert detected
        rows.append(dict(suite=tag,calls=i,different_math=different,detected=detected,
                 first=first,clean_peak_relative=err,fault_peak_relative=peak,
                 omitted_1=circuit_indices[0],omitted_2=circuit_indices[1],
                 extra_1=circuit_indices[2],extra_2=circuit_indices[3]))
        print('collision',tag,different,detected,first,flush=True)
    return rows

def pairwise(x):
    """Mirror the real-valued pairwise layout in NumPy v2.5.5 loops_utils.h.src."""
    n=len(x)
    if n<8:
        acc=np.float32(-0.)
        for v in x:acc=np.float32(acc+v)
        return acc
    if n<=128:
        r=x[:8].copy()
        for j in range(8,n//8*8,8):r+=x[j:j+8]
        z=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]))
        for c in x[n//8*8:]:z+=c
        return z
    j=n//16*8
    return pairwise(x[:j])+pairwise(x[j:])

def stock_check():
    rng=np.random.default_rng(BASE)
    out=[]
    for K in range(1,701):
        count=0;err=0.
        for it in range(16):
            twice=rng.integers(0,2001,K)
            rank=(1+.5*twice).astype('f4')
            val=1./rank
            assert val.dtype==np.float32
            count+=int(pairwise(val)==val.sum())
            want=np.mean(1./rank.astype('f8'))
            err=max(err,abs(float(val.mean())/want-1))
        out.append(dict(K=K,tests=16,equal=count,max_rel=err))
        assert err<float(E.gamma)
    print('sum matches',sum(t['equal'] for t in out),'out of',sum(t['tests'] for t in out),flush=True)
    return out

def elapsed(b,k,seed,one):
    tree=b.tree;stock=b.stock
    t=time.perf_counter();err=0.
    if k=='direct':
        # Only re-evaluates this particular recorded matrix.
        r=tree(one)
        calls=1;val=float(r);label='tree'
    elif k in ('smoke','code50'):
        for calls,(name,x,y) in enumerate(patterns() if k=='smoke' else code50(),1):
            r=Q(float(tree(x)))
            assert abs(r-y)<=GAMMA*y
            err=max(err,float(abs(r-y)/y))
        label='tree';val=err
    elif k.startswith('abs'):
        bound=EPS if k=='abs5' else GAMMA
        res=robust.check(lambda u:tree(u.reshape(B,M+1).astype('f4')),B,M,bound,20,seed)
        assert res.passed
        calls=res.calls;label='tree';val=res.largest_error
    else:
        d={'anchor':A,'relative':D,'stock_44':D,'stock_86':E}[k]
        label='stock' if k.startswith('stock') else 'tree'
        res=rel.audit(tree if label=='tree' else stock,d,seed)
        assert res.passed
        calls=res.calls;val=res.largest_rel
    t=time.perf_counter()-t
    return dict(strategy=k,seed=seed,reducer=label,calls=calls,seconds=t,
                quantity='value' if k=='direct' else 'absolute' if k.startswith('abs') else 'relative',
                readout=val)

def bench(cache,out,repeats):
    out.mkdir(parents=True,exist_ok=True)
    b=Arithmetic(cache)
    write(out/'relative_stock.csv',stock_check())
    write(out/'relative_collision.csv',check_collision(b))
    summaries=[]
    for label,d in [('anchors',A),('single',D),('thirds',E)]:
        summaries.append(dict(strategy=label,B=B,m=M,gamma=str(d.gamma),low=d.low,high=d.high,
                          blocks=d.blocks,cuts=d.cuts,rounds=d.rounds,p_at_least=float(d.detect),
                          calls=d.calls,miss_at_most=float(d.risk)))
    write(out/'relative_designs.csv',summaries)
    rng=np.random.default_rng(BASE)
    x=rng.integers(-3500,3501,size=(B,M+1)).astype('f4')
    y=exact(x)
    assert b.tree(x)==rel.reference(x) and abs(float(b.tree(x))-float(y))<=float(GAMMA*y)
    assert abs(b.stock(x)-float(y))<=float(E.gamma*y)
    rows=[]
    for j in range(repeats):
        # Rotate the order. Keep host and input dimensions fixed.
        for k in rng.permutation(['direct','smoke','code50','abs5','absG','relative','anchor','stock_44','stock_86']):
            item=elapsed(b,str(k),BASE+j,x)
            print(j,k,item['calls'],round(item['seconds'],5),flush=True);rows.append(item)
    write(out/'relative_cost.csv',rows)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path.cwd())
    p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args()
    bench(a.cache,a.out,a.repeats)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
