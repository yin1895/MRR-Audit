"""Audit the two validation decisions and their test cost. No model dependencies.

This combines the separately checked validation, test, dropout and memory
summaries. The primary analysis remains in selection_outcomes.csv. See the
dated order of the linked plans before interpreting additional conditions.
"""
from fractions import Fraction as Q
from pathlib import Path
import argparse
import numpy as np
from native_summary import read,table,HERE,BASE
from refit_summary import SEEDS
from selection_summary import score
from selection_bounds import RULES
from dropout_summary import field
import sys
sys.path.insert(0,str(BASE))
from selection_guard import compare

INTERVAL = ('.43043','.43045')
TEST_LOWER = '.49203'
ERROR = '.00001'


def cert(k, name, i, seed, val=0, test=0):
    x=compare(k['val'][:,i], k['test'][:,i], INTERVAL, TEST_LOWER,
              validation_exceptions=int(val),test_exceptions=int(test),
              column_error=ERROR,aligned_error=ERROR)
    return dict(mode=name,seed=seed,criterion=RULES[i],
              val_h=int(val),test_h=int(test),val_first_loss=x.validation.first_unresolved,
              test_first_loss=x.test.first_unresolved,val_clean=float(x.validation.clean),
              test_clean=float(x.test.clean),val_cap=float(x.validation.upper),
              test_cap=float(x.test.upper),column_prefers_sthn=x.column_above,
              aligned_prefers_edge=x.aligned_below,forced=x.forced,
              cost_lower=float(x.guaranteed_loss) if x.guaranteed_loss is not None else '')


def fixed(dest):
    with np.load(dest/'selection_groups.npz',allow_pickle=False) as f:
        groups = dict(f)
    return [cert(groups,'equal',i, 'any') for i in range(len(RULES))]


def observed(dest):
    with np.load(dest/'selection_groups.npz',allow_pickle=False) as f:
        groups=dict(f)
    rows=[]
    for seed in SEEDS:
        bad={'eval':[],'active':[],'paired':[]}
        means={'eval':[],'active':[],'paired':[]}
        for split,prefix in [('val','selection_'),('test','refit_')]:
            k=groups[split][:,4].astype('i8')
            with np.load(dest/(prefix+'eval.npz'),allow_pickle=False) as z:
                x=dict(zip(z['columns'],z[f'seed{seed}'].T,strict=True))
                assert (x['empty_peers']>=k-1).all()
                assert np.all((x['rank']<=2/(k+1)) | (x['unequal_empty']>0))
                bad['eval'].append(np.count_nonzero(x['unequal_empty']))
                means['eval'].append(x['rank'].mean())
                # All empty histories need not have identical hidden representations.
                # Use the total count of empty peers as a condition on scores.
                saved=int(next(r for r in read(dest/(prefix+'diagnostics.csv'))
                            if int(r['seed'])==seed and r['panel']=='all')['unequal_empty_n'])
                assert saved==bad['eval'][-1]
            entry,=[r for r in read(dest/'paired_summary.csv') if r['split']==split and
                    r['weight']=='query' and int(r['seed'])==seed]
            bad['paired'].append(int(entry['unequal_empty_n']))
            if entry['reuse']=='True':
                assert bad['paired'][-1]==bad['eval'][-1]
                means['paired'].append(means['eval'][-1])
            else:
                with np.load(dest/'paired_ranks.npz',allow_pickle=False) as u:
                    d,empty,equal,broken,eqbroken=u[split+str(seed)].astype('i8').T
                    assert (empty>=k-1).all()
                    assert np.all((2/(2+d)<=2/(k+1)) | (broken>0))
                    assert np.count_nonzero(broken)==bad['paired'][-1]
                    means['paired'].append((2/(2+d)).mean())
            assert abs(means['paired'][-1]-float(entry['aligned']))<5e-7
            with np.load(dest/'dropout_ranks.npz',allow_pickle=False) as z:
                d,empty,equal,broken,eqbroken=z[field(seed,0,split)].astype('i8').T
                assert (empty>=k-1).all()
                assert np.all((2/(2+d)<=2/(k+1)) | (broken>0))
                bad['active'].append(np.count_nonzero(broken))
                means['active'].append((2/(2+d)).mean())
        for name in bad:
            row=cert(groups,name,4,seed,*bad[name])
            assert row['val_cap']+1e-12>=means[name][0]
            assert row['test_cap']+1e-12>=means[name][1]
            rows.append(row)
    return rows


def alternative(dest):
    v=read(dest/'selection_summary.csv')
    y=read(dest/'refit_summary.csv')
    active=read(dest/'dropout_summary.csv')
    vv=[r for r in active if r['split']=='val']
    yy=[r for r in active if r['split']=='test']
    same=read(dest/'paired_summary.csv')
    paired_v=[r for r in same if r['split']=='val']
    paired_y=[r for r in same if r['split']=='test']
    base=read(dest/'memory_metrics.csv')
    assert Q(INTERVAL[0])<score(v,'mean','edge')<Q(INTERVAL[1])
    assert Q(TEST_LOWER)<score(y,'mean','edge')
    references={'edge':(score(v,'mean','edge'),score(y,'mean','edge'))}
    for rule in ('batch','earlier'):
        references[rule]=tuple(float(next(r['mrr'] for r in base if
                     r['split']==split and r['prefix']==rule)) for split in ('val','test'))
    rows=[]
    for seed in ('mean',*SEEDS):
        for name,(a,b) in references.items():
            for mode,m1,m2 in [('eval',v,y),('paired',paired_v,paired_y),('active',vv,yy)]:
                x=score(y if mode=='eval' else paired_y,seed,'aligned')
                val=score(v if mode=='eval' else paired_v,seed,'aligned')
                reference = name if val<a else 'sthn' if val>a else 'unresolved'
                values = {name:b, 'sthn':x}
                ref = values.get(reference)
                for pipeline, how in [('released','batch'),('released','query'),
                                      ('slice','query'),('aligned','query'),('aligned','batch')]:
                    e=score(m1,seed,pipeline,how)
                    r=score(m2,seed,pipeline,how)
                    chosen = 'sthn' if e>a else name if e<a else 'unresolved'
                    selected = values.get(chosen)
                    rows.append(dict(seed=seed,baseline=name,mode=mode,pipeline=pipeline,weight=how,
                                    sthn_val=e,reference_val=a,choice=chosen,
                                    sthn_apparent_test=r,reference_test=b,aligned_eval_val=val,
                                    aligned_eval_test=x,repaired_choice=reference,
                                    decision_changed=chosen!=reference,below_column_floor_val=a<.5,
                                    below_column_floor_test=b<.5,
                                    chosen_clean_test='' if selected is None else selected,
                                    cost='' if ref is None or selected is None else ref-selected))
    return rows

def run(dest,check,bounds):
    rows=fixed(dest)
    table(dest/'choice_ceilings.csv',rows,check=check)
    for r in rows:
        print(r['criterion'],r['forced'],r['val_first_loss'],r['test_first_loss'],r['cost_lower'])
    if bounds:
        return
    with_errors=observed(dest)
    table(dest/'choice_robustness.csv',with_errors,check=check)
    for r in with_errors:
        print(r['mode'],r['seed'],r['val_h'],r['test_h'],r['forced'],r['cost_lower'])
    replay=alternative(dest)
    primary=read(dest/'selection_outcomes.csv')
    for r in replay:
        if r['baseline']=='edge' and r['mode']=='eval':
            q,=[p for p in primary if p['baseline']=='edge' and p['seed']==str(r['seed']) and
                p['weight']==r['weight'] and p['pipeline']==r['pipeline']]
            assert q['choice']==r['choice'] and q['reference_choice']==r['repaired_choice']
            if r['cost']!='':
                assert abs(r['cost']-float(q['cost_against_reference']))<1e-12
    table(dest/'choice_modes.csv',replay,check=check)
    for r in replay:
        if r['pipeline']=='released' and r['weight']=='batch' and r['seed']=='mean':
            print('decision',r['baseline'],r['mode'],r['choice'],r['repaired_choice'],r['cost'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--write',action='store_true')
    g.add_argument('--check',action='store_true')
    p.add_argument('--folder',type=Path,default=HERE)
    p.add_argument('--bounds',action='store_true')
    args=p.parse_args()
    run(args.folder,args.check,args.bounds)
