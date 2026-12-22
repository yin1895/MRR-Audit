"""Apply batch-level all-input bounds to aligned fixed predictors only.
Drop EdgeBank, which uses a separate per-query path. Avoid counting convenience averages.
"""
import csv,sys
from pathlib import Path
from itertools import combinations
import numpy as np
from statistics_blocks import read
import pandas as pd

def run(name):
    d,n,seeds,eps=read(name)
    methods=['recency_online','popularity_frozen','popularity_online',
               'edge_frequency_frozen','seen_edge_frozen','head101','head102','head103',*seeds]
    z=pd.read_csv('pooled.csv')
    z=z[(z.path=='repaired')&(z.data==name)].set_index('B').loc[n]
    assert z.exact_wiring.all()
    # If each fresh scalar may differ from its mathematical value, both
    # the estimated discrepancy and the final reported scalar must be covered.
    level=float(np.average(z.radius+z.eps,weights=n))+1e-11
    gamma=float(np.average(z.gamma,weights=n))+1e-11
    assert abs(gamma-eps)<1e-12
    q=[]
    for a,b in combinations(methods,2):
        g=np.average(d[a][:,0]-d[b][:,0],weights=n)
        q.append(dict(data=name,A=a,B=b,queries=n.sum(),gap=g,unknown_K_threshold=2*level,
                    unknown_K_safe=abs(g)>2*level,equal_K_threshold=2*gamma,equal_K_safe=abs(g)>2*gamma))
    return q

if __name__=='__main__':
    out=pd.DataFrame(run('software')+run('github'))
    assert len(out)==110
    out.to_csv('batch_decisions.csv',index=False)
    print(out.groupby('data').agg(dict(gap='size',unknown_K_threshold='max',unknown_K_safe='sum',
                                        equal_K_threshold='max',equal_K_safe='sum')).to_string())
