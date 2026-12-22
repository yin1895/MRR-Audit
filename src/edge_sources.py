"""Additional public EdgeBank path pinned to the same source snapshot."""
import sys,hashlib,requests
from pathlib import Path
FILES={
    'esw':'shenyangHuang/TGB/d25e8c1cd9e9a43b8ce01e55452a61e1ab219be7/examples/linkproppred/thgl-software/edgebank.py',
    'egh':'shenyangHuang/TGB/d25e8c1cd9e9a43b8ce01e55452a61e1ab219be7/examples/linkproppred/thgl-github/edgebank.py',
    'epred':'shenyangHuang/TGB/d25e8c1cd9e9a43b8ce01e55452a61e1ab219be7/modules/edgebank_predictor.py',
}

def source(root,fetch=False):
    dest=root/'rankv'/'edgetest'
    dest.mkdir(exist_ok=True,parents=True)
    lines=[]
    for key,url in FILES.items():
        p=dest/(key+'.py')
        if fetch and not p.exists():
            r=requests.get('https://raw.githubusercontent.com/'+url,timeout=45);r.raise_for_status()
            p.write_bytes(r.content)
        lines.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name)
    check=Path(__file__).with_name('edge_sources.sha256')
    s='\n'.join(lines)+'\n'
    if fetch and not check.exists():check.write_text(s,encoding='ascii',newline='\n')
    assert check.read_text()==s
    return dest
if __name__=='__main__':print(source(Path(sys.argv[1]),True))
