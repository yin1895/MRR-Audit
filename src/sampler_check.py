"""Compile the pinned sampler class and check every real adjacency row at an upper cutoff.
Requires g++ and OpenMP on Linux, or WSL with them and Python 3 on Windows.
Use an external cache that already contains the verified traces and TGB sources.
"""
import argparse,sys,hashlib,csv,subprocess,tempfile,os
from pathlib import Path
PIN='bd5430bdfcbd8fb8c6807d5592916e663b7cebafed95891b4f4303a4162dff3c'
PRELUDE=r"""
#include <cassert>
#include <algorithm>
#include <vector>
#include <fstream>
#include <numeric>
"""
DRIVER=r"""
template<class T>
void read_vec(std::ifstream& f, std::vector<T>& v) {
    f.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(T));
    assert(f.good());
}
int main(int argc, char** argv) {
    static_assert(sizeof(int)==4 && sizeof(float)==4);
    assert(argc==2);
    std::ifstream f(argv[1],std::ios::binary);
    std::vector<int> header(2);
    read_vec(f,header);
    int n=header[0], m=header[1];
    assert(n>0 && n<20000000 && m>0 && m<60000000);
    std::vector<int> p(n+1),dst(m),eid(m);
    std::vector<float> ts(m);
    read_vec(f,p);read_vec(f,dst);read_vec(f,eid);read_vec(f,ts);
    assert(f.peek()==std::char_traits<char>::eof() && p[0]==0 && p[n]==m);
    const int cap=50;
    const float late=(*std::max_element(ts.begin(),ts.end()))+16384.0f;
    std::vector<int> widths{cap};
    omp_set_dynamic(0);
    ParallelSampler sampler(p,dst,eid,ts,32,1,1,widths,true,false,1,0.0f);
    sampler.reset();
    const int chunk=65536;
    long long zero=0,one=0,two=0,returned=0,omitted=0;
    for(int offset=0;offset<n;offset+=chunk) {
        int sz=std::min(chunk,n-offset);
        std::vector<int> nodes(sz);
        std::iota(nodes.begin(),nodes.end(),offset);
        std::vector<float> when(sz,late);
        sampler.sample(nodes,when);
        assert(sampler.ret.size()==1);
        const auto &r=sampler.ret[0];
        assert(r.eid.size()==r.row.size());
        size_t k=0;
        for(int i=0;i<sz;++i) {
            int l=p[i+offset],h=p[i+offset+1],d=h-l;
            assert(0<=l && l<=h && h<=m);
            int expected=std::min(cap,std::max(0,d-1));
            for(int j=0;j<expected;++j,++k) {
                assert(k<r.row.size() && r.row[k]==i && r.eid[k]==eid[h-1-j]);
                assert(r.eid[k]!=eid[l]);
            }
            assert(k==r.row.size() || r.row[k]>i);
            if(d==0) ++zero;
            if(d==1) ++one;
            if(d==2) ++two;
            if(d>0 && d<=cap) ++omitted;
        }
        assert(k==r.row.size());
        returned+=k;
    }
    assert(one>0 && two>0);
    std::cout << n << " " << m << " " << zero << " " << one << " " << two
              << " " << returned << " " << omitted << std::endl;
}
"""

def compile_and_test(source,files):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==PIN
    s=source.read_text(encoding='utf8')
    # Keep the complete two C++ classes. Remove only includes for the Python
    # interface, its namespace alias, and the binding layer following the sampler.
    part=s[:s.index('template <typename T>')]
    part='\n'.join(t for t in part.splitlines()
                if not (t.startswith('#include <pybind11/') or t=='namespace py = pybind11;'))
    assert 'class TemporalGraphBlock' in part and 'class ParallelSampler' in part
    assert 'py::' not in part and 'k > std::max(s_search, e_search - neighs); k--' in part
    with tempfile.TemporaryDirectory(prefix='audit-sampler-') as tmp:
        d=Path(tmp);code=d/'replay.cpp';exe=d/'replay'
        code.write_text(PRELUDE+part+'\n'+DRIVER,encoding='utf8')
        subprocess.run(['g++','-std=gnu++17','-fopenmp','-O2',str(code),'-o',str(exe)],check=True)
        for file in files:
            r=subprocess.run([str(exe),str(file)],check=True,text=True,capture_output=True)
            print(r.stdout.strip(),flush=True)

def prepare(root,dest,tag):
    from trace import edges
    import numpy as np
    a=edges(root,tag)
    n=int(a[:,1:3].max())+1
    count=np.bincount(a[:,1],minlength=n)
    ptr=np.r_[0,count.cumsum()].astype('<i4')
    order=np.argsort(a[:,1],kind='stable')
    assert np.all(a[1:,0]>=a[:-1,0])
    with dest.open('wb') as f:
        np.array([n,len(a)],dtype='<i4').tofile(f)
        ptr.tofile(f)
        a[order,2].astype('<i4').tofile(f)
        order.astype('<i4').tofile(f)
        a[order,0].astype('<f4').tofile(f)
    return [n,len(a),*[int(np.sum(count==i)) for i in range(3)],
            int(np.clip(count-1,0,50).sum()),int(((count>=1)&(count<=50)).sum())]

def verify(root,backend):
    from sources import check
    src=check(root)/'modules'/'sampler_core.cpp'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==PIN
    # Check that the earlier source has exactly the same sampler before
    # interpreting the cap in conjunction with the older baseline.
    import requests
    old=root/'edgeHistory'/'modules'/'sampler_core.cpp'
    if not old.exists():
        rev='6c5a94a75a07a3d74171b41b1f7f7e6d0a7e5c91'
        r=requests.get(f'https://raw.githubusercontent.com/shenyangHuang/TGB/{rev}/modules/sampler_core.cpp',timeout=60)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest()!=PIN:raise ValueError('sampler digest')
        old.parent.mkdir(exist_ok=True,parents=True)
        old.write_bytes(r.content)
    assert src.read_bytes()==old.read_bytes()
    tags=('software','github')
    rows=[]
    with tempfile.TemporaryDirectory(prefix='sampler-input-',dir=root) as d:
        files=[Path(d)/(tag+'.bin') for tag in tags]
        expected=[prepare(root,file,tag) for file,tag in zip(files,tags)]
        def convert(p):
            x=subprocess.check_output(backend+['wslpath','-a','-u',str(p.resolve())],text=True)
            return x.strip()
        if backend:
            cmd=backend+['python3',convert(Path(__file__)),'--compile',convert(src),*map(convert,files)]
        else:
            cmd=[sys.executable,str(Path(__file__).resolve()),'--compile',str(src),*map(str,files)]
        out=subprocess.check_output(cmd,text=True)
        values=[list(map(int,line.split())) for line in out.splitlines() if line.strip()]
        assert values==expected,(values,expected)
        for tag,entry in zip(tags,values):
            row=dict(data=tag,sha256=PIN)
            row.update(zip(('nodes','events','degree_zero','degree_one','degree_two','output_edges','lost_first_within_50'),entry))
            row.update(all_rows_checked=True,all_edge_ids_checked=True,identical_historical_source=True)
            print(row,flush=True)
            rows.append(row)
    with open('sampler_check.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    if len(sys.argv)>=4 and sys.argv[1]=='--compile':
        compile_and_test(Path(sys.argv[2]),sys.argv[3:])
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument('cache',type=Path)
        p.add_argument('--wsl',metavar='DISTRO',help='Windows only, e.g. Debian')
        a=p.parse_args()
        if os.name=='nt' and not a.wsl:p.error('provide a WSL distribution with g++ and OpenMP')
        verify(a.cache.resolve(),['wsl.exe','--distribution',a.wsl,'--exec'] if a.wsl else [])
