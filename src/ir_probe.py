"""Call the six interface probes on two MTEB routines and three full RetrievalMRR releases."""
from pathlib import Path
import csv,json,subprocess,sys
from rank_report import probe
from ir_versions import wheel,RELEASES

def run(cache,ver):
    if ver in RELEASES:sys.path.insert(0,str(wheel(cache,ver)))
    import torch,torchmetrics
    from torchmetrics.retrieval import RetrievalMRR
    assert torchmetrics.__version__==ver
    def evaluate(s,ids,t,k):
        m=RetrievalMRR(top_k=k or None)
        labels=torch.zeros(len(s),dtype=torch.long);labels[t]=1
        m.update(torch.tensor(s),labels,indexes=torch.zeros_like(labels))
        return float(m.compute())
    print(json.dumps(probe(evaluate)))

def main(cache):
    from ir_replay import Released,output
    from ir_inputs import load_inputs
    methods=Released(load_inputs(cache,True))
    rows=[]
    def add(name,result):
        rows.append(dict(evaluator=name,**result.pop('answers'),**result))
    for name,method in [('mteb-2.18.7',methods.old),('mteb-2.28.13',methods.new)]:
        def evaluate(s,ids,t,k):
            a=method({'q':{ids[t]:1}},{'q':dict(zip(ids,map(float,s)))},[k])
            return a[f'MRR@{k}'][0]
        add(name,probe(evaluate))
    for ver in [*RELEASES,'1.9.0']:
        r=subprocess.check_output([sys.executable,'-X','utf8',str(Path(__file__).resolve()),
                                  str(cache),ver],text=True)
        add('torchmetrics-'+ver,json.loads(r))
    assert [x['id_sensitive'] for x in rows]==[False,True,False,False,False]
    assert [x['sign_sensitive'] for x in rows]==[False,False,False,True,True]
    assert rows[0]['input_order_sensitive'] and not rows[1]['input_order_sensitive']
    for row in rows:print(row,flush=True)
    output('ir_probes',rows)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    path=Path(sys.argv[1]).resolve()
    if len(sys.argv)==3:run(path,sys.argv[2])
    else:main(path)
