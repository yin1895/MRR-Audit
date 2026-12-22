"""Fetch published wheels (verify hashes). Read metric source and metadata only."""
from pathlib import Path
import hashlib,zipfile,concurrent.futures,sys,requests
VERSIONS=[('ogb','1.3.3'),('ogb','1.3.6'),('py-tgb','0.8.0'),('py-tgb','0.9.2'),('py-tgb','2.0.0'),('py-tgb','2.3.0')]
def fetch(root,pkg,version):
    p=root/'rankv'/(pkg+'-'+version)
    p.mkdir(exist_ok=True,parents=True)
    data=requests.get(f'https://pypi.org/pypi/{pkg}/{version}/json',timeout=35).json()
    url=next(z for z in data['urls'] if z['packagetype']=='bdist_wheel')
    wheel=p/url['filename']
    if not wheel.exists():
        r=requests.get(url['url'],timeout=60);r.raise_for_status()
        wheel.write_bytes(r.content)
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()==url['digests']['sha256']
    with zipfile.ZipFile(wheel) as f:
        names=['ogb/linkproppred/evaluate.py','ogb/linkproppred/master.csv'] if pkg=='ogb' else ['tgb/linkproppred/evaluate.py']
        for name in names:
            (p/Path(name).name).write_bytes(f.read(name))
    return [hashlib.sha256((p/Path(name).name).read_bytes()).hexdigest()+'  '+p.name+'/'+Path(name).name for name in names]
if __name__=='__main__':
    root=Path(sys.argv[1])
    with concurrent.futures.ThreadPoolExecutor(4) as e:
        lines=[x for a in e.map(lambda args:fetch(root,*args),VERSIONS) for x in a]
    s='\n'.join(lines)+'\n'
    file=Path(__file__).with_name('packages.sha256')
    if file.exists():assert file.read_text()==s
    else:file.write_text(s,encoding='utf8',newline='\n')
    print(s)
