"""Collect native replay summaries or recheck them offline (NumPy only)."""
from pathlib import Path
import hashlib,argparse,csv
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
SEEDS=(123,124,125)
ALL=tuple(range(374))
DESIGN=tuple(1+j*371//15 for j in range(16))
CHECK=(0,)+DESIGN+(373,)
HASHES=('features','time','count','position','history_lengths')
COLUMNS=('rank','empty_cap','unequal_empty','fixed','uniform','min','max','cap_equal','perm_cap',
        'equal_peers','empty_peers','split_broken','joint','joint_broken','double','double_broken',
        'joint_logit_max','double_logit_max','projected','nonidentical_empty','projected_logit_max')
def read(f):
    with f.open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))
def table(p,rows,check=False):
    if check:
        for a,b in zip(rows,read(p),strict=True):
            assert list(a)==list(b)
            for k,v in a.items():
                if isinstance(v,(float,np.floating)):assert abs(v-float(b[k]))<5e-12,(p,k,v,b[k])
                else:assert str(v)==b[k],(p,k,v,b[k])
    else:
        with p.open('w',encoding='utf8',newline='') as h:
            w=csv.DictWriter(h,fieldnames=rows[0].keys())
            w.writeheader();w.writerows(rows)

def gather(src,dest,choices,stages,seeds=SEEDS,prefix='native_'):
    for stage,indices in zip(stages,choices,strict=True):
        records=[];a={f'seed{k}':[] for k in seeds}
        for i in indices:
            f=src/f'{stage}_{i:03}'
            for row in read(f.with_suffix('.csv')):
                if 'index' in row:assert int(row['index'])==i
                records.append(dict(index=i,**{k:v for k,v in row.items() if k!='index'}))
            if stage=='checked':continue
            with np.load(f.with_suffix('.npz'),allow_pickle=False) as z:
                assert set(z)==set(a)
                for k in a:a[k].append(z[k])
        table(dest/(prefix+stage+'.csv'),records)
        if stage=='checked':continue
        np.savez_compressed(dest/(prefix+stage+'.npz'),index=np.asarray(indices),
                columns=np.array(COLUMNS if stage=='eval' else COLUMNS[:3]),
                **{k:np.concatenate(v) for k,v in a.items()})

def collect_earlier(dest,files):
    """Files are from native_path.py, before batching equal-time calls."""
    if not files:return
    rec=[];val={}
    for rep,src in enumerate(files):
        a=read(src.with_suffix('.csv'))
        with np.load(src.with_suffix('.npz'),allow_pickle=False) as f:
            for k,v in f.items():val[f'rep{rep}_'+k]=v
        for row in a:rec.append(dict(trial=rep,**row))
    table(dest/'native_one_root.csv',rec)
    np.savez_compressed(dest/'native_one_root.npz',**val)

def check_earlier(folder,lookup,data):
    if not (folder/'native_one_root.csv').exists():return []
    rows=[]
    with np.load(folder/'native_one_root.npz',allow_pickle=False) as f:
        for a in read(folder/'native_one_root.csv'):
            start=int(a['start']);seed=int(a['seed']);mode=a['mode']
            trial=int(a['trial'])
            b=lookup[start,seed,mode];idx=int(b['index'])
            common=[k for k in a if k in b and k!='digest']
            diff=[k for k in common if a[k]!=b[k]]
            assert not diff,(a['start'],seed,mode,diff)
            width=0
            if mode!='released':
                z=f[f'rep{trial}_{mode}_{seed}']
                y=data[idx,seed,mode]
                width=z.shape[1]
                assert width<=y.shape[1] and np.array_equal(z,y[:,:width])
            rows.append(dict(trial=trial,index=idx,seed=seed,mode=mode,
                      same_scalars=True,query_columns=width,digest_equal=a['digest']==b['digest']))
    return rows
def per(stage,folder,indices,layout,lookup,details,seeds=SEEDS,prefix='native_'):
    rows=read(folder/f'{prefix}{stage}.csv')
    assert len(rows)==len(indices)*len(seeds)*(2 if stage=='eval' else 1)
    by_mode={};count=0
    for r in rows:
        k=int(r['index']);seed=int(r['seed']);mode=r['mode']
        assert k in indices and seed in seeds
        assert mode in (['released','aligned'] if stage=='eval' else ['strict'])
        l,b=layout[k]
        assert (int(r['start']),int(r['n']),int(r['roots']))==(l,b,b*1002)
        assert (l,seed,mode) not in lookup
        lookup[l,seed,mode]=r
        width=20 if mode=='released' else 1000
        groups=(b*1002)//(width+2)
        assert int(r['slots'])==groups*(width+2)
        n=int(r['opponents']);h=int(r['higher']);t=int(r['tied'])
        assert n==(width+1)*groups-1 and min(h,t)>=0 and h+t<=n
        assert abs(1-(h/2+t/3)/n-float(r['column']))<=5e-7
        assert float(r['column'])>=.5-5e-7 and len(bytes.fromhex(r['digest']))==32
        if mode!='strict':
            v=int(r['changed_inputs']);s=int(r['changed_logits']);first=int(r['first_changed'])
            assert int(r['encode_chunk'])==0 and 0<=v<=b and first in (0,1)
            if mode=='released':
                assert groups>=2*b and first==0 and 0<=s<=21*v and r['mrr']==''
            else:
                assert groups==b and first<=int(s>0) and s<=v
        by_mode[k,seed,mode]=r
    with np.load(folder/f'{prefix}{stage}.npz',allow_pickle=False) as f:
        assert np.array_equal(indices,f['index'])
        cols=COLUMNS if stage=='eval' else COLUMNS[:3]
        assert tuple(map(str,f['columns']))==cols
        for seed in seeds:
            z=f['seed'+str(seed)]
            assert z.dtype==np.float64 and np.isfinite(z).all() and z.shape[1]==len(cols)
            start=0
            for idx in indices:
                n=layout[idx][1]
                mode='aligned' if stage=='eval' else 'strict'
                r=by_mode[idx,seed,mode]
                x=z[start:start+n];start+=n
                assert x.shape==(n,len(cols))
                details[idx,seed,mode]=x
                assert abs(x[:,0].mean()-float(r['mrr']))<5e-7
                assert abs(x[:,1].mean()-float(r['cap']))<2e-12
                assert np.count_nonzero(x[:,0]>x[:,1])==int(r['above'])
                assert x[:,2].sum()==int(r['unequal'])
                peer_counts=np.rint(2/x[:,1]-2).astype('i8')
                assert peer_counts.sum()==int(r['peers']) and (peer_counts>=0).all() and (peer_counts<=1000).all()
                assert np.array_equal(2/(2+peer_counts),x[:,1])
                if stage=='strict':
                    assert not x[:,2].any() and np.all(x[:,0]<=x[:,1]);continue
                d=dict(zip(cols,x.T))
                assert np.array_equal(d['rank'],d['fixed']) and np.array_equal(peer_counts,d['empty_peers'])
                assert np.all(d['min']<=d['fixed']) and np.all(d['fixed']<=d['max'])
                assert np.all(d['min']-2e-12<=d['uniform']) and np.all(d['uniform']<=d['max']+2e-12)
                assert np.all(d['uniform']<=d['perm_cap']+2e-12)
                assert np.all(d['equal_peers']<=d['empty_peers'])
                assert np.all(d['split_broken']<=d['unequal_empty'])
                assert np.array_equal(d['cap_equal'],2/(2+d['equal_peers']))
                assert (d['projected']<=d['cap_equal']).all()
                count_equal=d['equal_peers'].astype('i8')+1
                H=np.r_[0.,np.cumsum(1./np.arange(1,1002))]
                assert np.allclose(d['perm_cap'],H[count_equal]/count_equal,rtol=0,atol=1e-12)
                for k,m in (('split_broken','fixed'),('joint_broken','joint'),('double_broken','double')):
                    assert ((0<=d[k])&(d[k]<=d['equal_peers'])).all()
                    assert ((d[m]<=d['cap_equal'])|(d[k]>0)).all()
                for k in ['fixed','uniform','min','max','joint','double','projected']:
                    assert ((d[k]>=1/1001-1e-12)&(d[k]<=1)).all()
            assert start==len(z)
    return by_mode

def input_checks(folder,layout,by,idx,chosen,seeds=SEEDS,prefix='native_'):
    chrono=read(folder/(prefix+'state.csv'))
    ref={(int(r['index']),r['layout']):r for r in chrono}
    assert len(ref)==len(chrono)==2*len(layout)
    for j in idx:
        for mode in ('released','aligned'):
            r=ref[j,mode]
            for seed in seeds:
                v=by[j,seed,mode]
                for name in (*HASHES,'start','n','roots'):assert r[name]==v[name]
                assert r['kept']==v['slots'] and r['edges']==v['sampler_edges']
                assert all(len(bytes.fromhex(r[k]))==32 for k in HASHES)
    seen=set()
    for r in read(folder/(prefix+'checked.csv')):
        key=int(r['index']),r['layout']
        assert key not in seen and int(r['tested'])==1
        seen.add(key)
        for name,value in ref[key].items():assert value==r[name],(name,key)
    assert seen=={(i,z) for i in chosen for z in ['released','aligned']}

def reference():
    edge=read(BASE/'public_edgebank_software.csv')
    rec=[r for r in read(BASE/'baselines_software.csv') if r['score']=='recency_online']
    fit={k:read(BASE/f'sthn_software_{k}_2_0_0.csv') for k in SEEDS}
    layout=[(int(r['start']),int(r['n'])) for r in edge]
    assert len(layout)==374 and layout[0]==(1266335,265) and layout[-1]==(1489800,6)
    assert sum(t[1] for t in layout)==223471 and all(t[1]==600 for t in layout[1:-1])
    for q in [rec,*fit.values()]:assert [(int(r['start']),int(r['n'])) for r in q]==layout
    return layout,edge,rec,fit

def summarize(tag,ids,layout,by,detail,edge,rec,fit,seed):
    n=np.array([layout[j][1] for j in ids])
    a=[by[j,seed,'aligned'] for j in ids]
    u=[by[j,seed,'released'] for j in ids]
    e=[edge[j] for j in ids]
    c=[rec[j] for j in ids]
    v=np.concatenate([detail[i,seed,'aligned'] for i in ids])
    x=dict(zip(COLUMNS,v.T))
    assert len(v)==n.sum()
    def vec(a,k):return np.array([float(r[k]) for r in a])
    y=dict(released=vec(u,'column'),slice=vec(a,'column'),aligned=vec(a,'mrr'),
           recency=vec(c,'correct'),recency_slice=vec(c,'only_bad_reducer'),edge=vec(e,'mrr'))
    if fit is not None:
        s=[fit[seed][j] for j in ids]
        y.update(strict=vec(s,'mrr'),strict_slice=vec(s,'example_reducer'))
    rows=[]
    for how,w in [('query',n),('batch',np.ones(len(n)))]:
        item=dict(panel=tag,seed=seed,batches=len(n),queries=n.sum(),weight=how)
        item.update({k:np.average(z,weights=w) for k,z in y.items()})
        item.update(fixed_gap=item['aligned']-item['recency'],slice_gap=item['slice']-item['recency'],
                 released_gap=item['released']-item['edge'],aligned_gap=item['aligned']-item['edge'],
                 shared_slice_gap=item['slice']-item['recency_slice'],edge_slice_gap=item['slice']-item['edge'])
        rows.append(item)
    stat=dict(panel=tag,seed=seed,n=n.sum())
    for k in ['fixed','uniform','min','max','empty_cap','cap_equal','perm_cap','joint','double','projected']:
        stat[k]=x[k].mean()
    for k in ['equal_peers','empty_peers','unequal_empty','split_broken','joint_broken','double_broken','nonidentical_empty']:
        stat[k]=int(x[k].sum());stat[k+'_n']=int((x[k]>0).sum())
    for k in ['fixed','joint','double','projected']:
        stat[k+'_above']=int((x[k]>x['cap_equal']).sum())
        stat[k+'_changes']=int((x[k]!=x['fixed']).sum())
    stat['role_advantaged']=int((x['fixed']>x['uniform']+1e-14).sum())
    stat['role_disadvantaged']=int((x['fixed']<x['uniform']-1e-14).sum())
    for k in ['joint_logit_max','double_logit_max','projected_logit_max']:stat[k]=x[k].max()
    for layer,items in [('released',u),('aligned',a)]:
        for field in ['changed_inputs','changed_logits','first_changed']:
            stat[layer+'_'+field]=int(vec(items,field).sum())
        stat[layer+'_any_batches']=int((vec(items,'changed_logits')>0).sum())
    blocks=[]
    if tag=='all':
        for k in range(0,len(ids),10):
            stop=min(k+10,len(ids))
            r=dict(seed=seed,first_batch=k,last_batch=stop-1,n=sum(n[k:stop]))
            r.update({key:np.average(x[k:stop],weights=n[k:stop]) for key,x in y.items()})
            r.update(fixed_gap=r['aligned']-r['recency'],slice_gap=r['slice']-r['recency'],
                     released_gap=r['released']-r['edge'],aligned_gap=r['aligned']-r['edge'],
                     shared_slice_gap=r['slice']-r['recency_slice'],edge_slice_gap=r['slice']-r['edge'])
            r['shared_reversal']=r['fixed_gap']*r['shared_slice_gap']<0
            r['edge_slice_reversal']=r['aligned_gap']*r['edge_slice_gap']<0
            r['fixed_reversal']=r['fixed_gap']<0<r['slice_gap']
            r['pipeline_reversal']=r['aligned_gap']<0<r['released_gap']
            blocks.append(r)
    return rows,stat,blocks

def run(src,dest,first=None,partial=False):
    layout,edge,rec,fit=reference()
    if src:
        dest.mkdir(parents=True,exist_ok=True)
        idx=tuple(i for i in ALL if (src/f'eval_{i:03}.npz').exists())
        selected=tuple(i for i in CHECK if (src/f'checked_{i:03}.csv').exists() and i in idx)
        if not partial:assert idx==ALL and selected==CHECK
        gather(src,dest,(idx,selected,selected),('eval','checked','strict'))
        collect_earlier(dest,first)
    else:idx=ALL;selected=CHECK
    by={};lookup={};detail={}
    for stage,indices in [('eval',idx),('strict',selected)]:
        by.update(per(stage,dest,indices,layout,lookup,detail))
    input_checks(dest,layout,by,idx,selected)
    subsets=[]
    for i in selected:
        for k in SEEDS:
            r=by[i,k,'strict'];a=fit[k][i]
            g=dict(index=i,seed=k)
            for x,y in [('mrr','mrr'),('column','example_reducer'),('cap','cap')]:
                g[x+'_delta']=float(r[x])-float(a[y])
                assert abs(g[x+'_delta'])<=5e-7
            subsets.append(g)
    checks=check_earlier(dest,lookup,detail)
    panels=[('preview',idx)] if partial else [('all',idx),('design16',DESIGN),('checked18',CHECK)]
    means=[];diag=[];blocks=[]
    for tag,ids in panels:
        for seed in SEEDS:
            rr,st,b=summarize(tag,ids,layout,by,detail,edge,rec,fit,seed)
            means+=rr;diag.append(st);blocks+=b
            print(tag,seed,tuple(round(rr[0][x],6) for x in ['released','slice','aligned','recency','edge']),
                 'pairs',st['equal_peers'],'broken',st['split_broken'],st['joint_broken'],st['double_broken'],
                 'blocks',sum(y['fixed_reversal'] for y in b),sum(y['pipeline_reversal'] for y in b))
    for tag,rows in [('summary',means),('diagnostics',diag),('blocks',blocks),('agreement',subsets),('earlier',checks)]:
        if rows:table(dest/('native_'+tag+'.csv'),rows,check=not src)
    print('checked batches',len(idx),'single-root checks',len(selected),'earlier digests equal',
          sum(r['digest_equal'] for r in checks),'of',len(checks))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--collect',type=Path)
    g.add_argument('--check',action='store_true')
    p.add_argument('--folder',type=Path,default=HERE,help='contains native_state.csv')
    p.add_argument('--earlier',type=Path,nargs='+')
    p.add_argument('--partial',action='store_true',help='preview in a separate folder')
    a=p.parse_args()
    if a.partial and (not a.collect or a.folder.resolve()==HERE):p.error('preview requires --collect and another folder')
    run(a.collect,a.folder,a.earlier,a.partial)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
