"""Strict CSV comparison, ignoring only declared elapsed time fields.
Usage: python compare_runs.py NEW_RESULTS [RECORDED_RESULTS] [OUT.csv]"""
from pathlib import Path
import sys,csv,hashlib
def read(p):
    with p.open('r',newline='',encoding='utf-8-sig') as f:
        src=csv.DictReader(f)
        kept=[k for k in src.fieldnames if k not in ('seconds','time_s')]
        return kept,sorted(tuple(x[k] for k in kept) for x in src),[s for s in src.fieldnames if s not in kept]
def main(current,ref,out):
    stats=[]
    for f in sorted(current.glob('*.csv')):
        g=ref/f.name
        if f.name in ('repeat.csv','repeat_traces.csv'):continue
        a,b,elapsed=read(f)
        aa,bb,_=read(g)
        assert a==aa and b==bb, (f.name,len(b),len(bb))
        h=hashlib.sha256(repr((a,b)).encode()).hexdigest()
        stats.append(dict(file=f.name,rows=len(b),ignored_columns=','.join(elapsed),
                   byte_identical=f.read_bytes()==g.read_bytes(),all_nontiming_fields_identical=True,sha256_sorted_fields=h))
    assert stats
    with out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
    print('Compared',len(stats),'files,',sum(x['rows'] for x in stats),'data rows,',
          sum(x['byte_identical'] for x in stats),'byte-identical files')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent,
         Path(sys.argv[3]) if len(sys.argv)>3 else Path('repeat.csv'))
