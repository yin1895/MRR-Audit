"""Strict array comparison of a fresh run against archived results, without pickle."""
import numpy as np
from pathlib import Path
import csv,sys,hashlib

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare(d,ref,out):
    results=[]
    for file in sorted(d.glob('*.npz')):
        path=ref/file.name
        native=digest(file)
        n=0
        with np.load(file,allow_pickle=False) as a,np.load(path,allow_pickle=False) as b:
            assert sorted(a.files)==sorted(b.files),(file.name,'members')
            for name in sorted(a.files):
                u,v=a[name],b[name]
                assert u.shape==v.shape and u.dtype==v.dtype,(file.name,name,'schema')
                if u.tobytes()!=v.tobytes():
                    raise AssertionError((file.name,name,'mismatch',np.count_nonzero(u!=v)))
                n+=u.size
            results.append(dict(file=file.name,arrays=len(a.files),entries=n,identical_values=True,
                identical_archive_bytes=native==digest(path),new_sha256=native))
    assert results
    with out.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    print('Compared',len(results),'archives',sum(x['arrays'] for x in results),'arrays',
          sum(x['entries'] for x in results),'entries',sum(x['identical_archive_bytes'] for x in results),
          'byte-identical archives')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    compare(*map(Path,sys.argv[1:]))
