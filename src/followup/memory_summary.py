"""Offline verification of the EdgeReMIND sensitivity comparison. NumPy only."""
from pathlib import Path
import argparse
import json
import numpy as np
from native_summary import HERE, read, table

REV = '41c0db2df31bf4ab60e6e4fec8176932314e3ec8'


def verify(dest):
    choices = json.loads((dest/'memory_curve.txt').read_text(encoding='utf8'))
    raw = np.asarray(choices['raw_val_mrr'])
    assert len(raw)==30 and np.all((raw>=1/1001) & (raw<=1))
    smooth = np.array([raw[max(i-1,0):i+2].mean() for i in range(30)])
    assert choices['labels']==[f'e{i+1}' for i in range(30)] and choices['smooth_window']==3
    assert np.allclose(smooth,choices['smoothed_val_mrr'],atol=1e-12,rtol=0)
    j = int(smooth.argmax())
    assert j==choices['best_idx'] and choices['best_label']==f'e{j+1}'
    assert raw[j]==choices['best_raw_val_mrr'] and smooth[j]==choices['best_smoothed_val_mrr']
    with np.load(dest/'memory_fit.npz',allow_pickle=False) as f:
        assert str(f['rev'])==REV and int(f['seed'])==1337
        assert f['theta'].shape==(14,15) and np.isfinite(f['theta']).all()
        assert f['bank'].shape==(3,3) and np.isfinite(f['bank']).all()
        assert (f['bank']>0).all()
        assert str(f['selected'])==choices['best_label'] and float(f['best'])==raw[j]
    print('EdgeReMIND selected',choices['best_label'],'raw validation MRR',round(raw[j],7))
    rows = read(dest/'memory_metrics.csv')
    assert len(rows)==4
    with np.load(dest/'memory_ranks.npz',allow_pickle=False) as f:
        assert set(f)=={s+'_'+p for s in ('val','test') for p in ('batch','earlier')}
        for i,r in enumerate(rows):
            name,rule = ('val','test')[i//2],('batch','earlier')[i%2]
            assert r['split']==name and r['prefix']==rule
            n = int(r['queries'])
            d = f[name+'_'+rule].astype('i8')
            assert d.shape==(n,) and n==(223469 if name=='val' else 223471)
            assert np.all((0<=d) & (d<=2000))
            mean = (2/(2+d)).mean()
            assert abs(mean-float(r['mrr']))<1e-12
            different = int((d!=f[name+'_batch']).sum())
            assert different==int(r['changed'])<=int(r['before'])+int(r['after'])<=n
            if rule=='batch':
                assert int(r['before'])==int(r['after'])==0
                assert abs(mean-float(r['native_mrr']))<1e-12
                assert i or abs(mean-raw[j])<1e-12
            else:
                assert r['native_mrr']==rows[i-1]['native_mrr']
            print(name,rule,round(mean,7),'changed ranks',different)
    return {(r['split'],r['prefix']):float(r['mrr']) for r in rows}


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=HERE)
    a=p.parse_args()
    verify(a.folder)
