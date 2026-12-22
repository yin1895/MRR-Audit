"""Keep alignment with the global batch index. The first and last can be partial."""
from pathlib import Path
import csv
import numpy as np

def intervals(lo,hi,b):
    if not (0<=lo<hi and b>0):
        raise ValueError('invalid batch limits')
    starts=np.r_[lo,np.arange((lo//b+1)*b,hi,b),hi]
    return zip(starts[:-1],starts[1:])

def append(name,row):
    header=not Path(name).exists()
    with open(name,'a',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=list(row))
        if header:out.writeheader()
        out.writerow(row)
