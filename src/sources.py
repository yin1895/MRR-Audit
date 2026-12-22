"""Retrieve the exact public example and library sources, never execute their training entry points."""
import sys,hashlib,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
REF='shenyangHuang/TGB/d25e8c1cd9e9a43b8ce01e55452a61e1ab219be7'
FILES=['tgb/linkproppred/evaluate.py','tgb/linkproppred/thg_negative_sampler.py',
       'tgb/utils/info.py','modules/sthn.py','modules/sampler_core.cpp',
       'tgb/utils/pre_process.py','tgb/linkproppred/dataset.py']
FILES+=['examples/linkproppred/thgl-'+s+'/sthn.py' for s in ['software','github','myket','forum']]
def pull(root,name):
    dst=root/'rankv'/name;dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.exists():
        r=requests.get('https://raw.githubusercontent.com/'+REF+'/'+name,timeout=35)
        r.raise_for_status()
        dst.write_bytes(r.content)
    return hashlib.sha256(dst.read_bytes()).hexdigest()+'  '+name
def check(root):
    base=root/'rankv'
    for line in Path(__file__).with_name('sources.sha256').read_text().splitlines():
        sha,name=line.split()
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==sha,name
    return base
if __name__=='__main__':
    root=Path(sys.argv[1])
    with ThreadPoolExecutor(4) as pool:
        out='\n'.join(pool.map(lambda f:pull(root,f),FILES))+'\n'
    loc=Path(__file__).with_name('sources.sha256')
    if loc.exists():assert loc.read_text()==out
    else:loc.write_text(out,encoding='ascii',newline='\n')
    print(out)
