"""Fetch checked byte ranges from the public TGB archive. No evaluator cache required."""
from pathlib import Path
import sys,struct,requests,zlib,hashlib,time,threading
from concurrent.futures import ThreadPoolExecutor
ENDPOINT='https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/thgl-'
ARCHIVES={'github':(589665629,137380700),'myket':(1682536423,404563378),
          'software':(1492169637,13041906),'forum':(2373351958,174511916)}
local=threading.local()
def read(name,start,size):
    if not hasattr(local,'s'):local.s=requests.Session()
    for i in range(5):
        try:
            url=ENDPOINT+name+'.zip'
            r=local.s.get(url,headers={'Range':f'bytes={start}-{start+size-1}'},timeout=(12,85))
            r.raise_for_status()
            assert r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{start+size-1}/{ARCHIVES[name][0]}'
            assert len(r.content)==size
            return r.content
        except Exception:
            if i==4:raise
            time.sleep(2**i)

def head(name,start):
    raw=read(name,start,200)
    sig,ver,flags,method,mt,md,crc,small,big,n,e=struct.unpack_from('<IHHHHHIIIHH',raw)
    assert sig==0x04034b50 and flags==0 and method==8
    return raw[30:30+n].decode(),start+30+n+e,crc,small,big

def member(root,name,idx):
    start=0 if idx==0 else ARCHIVES[name][1] if idx==1 else {'software':11351382,'github':122784507}[name]
    expect='thgl-'+name+('_edgelist.csv','_test_ns.pkl','_nodetype.csv')[idx]
    dst=root/expect
    sums={x.split()[1]:x.split()[0] for x in Path(__file__).with_name('trace.sha256').read_text().splitlines() if x}
    if dst.exists():
        with dst.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=sums[expect]:raise ValueError('cached data checksum mismatch: '+expect)
        print(expect,digest,flush=True)
        return dst
    file,offset,crc,small,big=head(name,start)
    assert file==expect
    if not dst.exists() or dst.stat().st_size!=big:
        partial=root/(file+'.part')
        decoder=zlib.decompressobj(-15)
        step=4<<20
        def part(i):return read(name,i+offset,min(step,small-i))
        with ThreadPoolExecutor(4) as pool,partial.open('wb') as out:
            for b in pool.map(part,range(0,small,step)):
                out.write(decoder.decompress(b))
            assert decoder.eof and not decoder.flush()
        partial.replace(dst)
    assert dst.stat().st_size==big
    c=0;h=hashlib.sha256()
    with dst.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            c=zlib.crc32(b,c);h.update(b)
    assert crc==c
    if h.hexdigest()!=sums[expect]:raise ValueError('downloaded data checksum mismatch: '+expect)
    print(file,h.hexdigest(),flush=True)
    return dst

if __name__=='__main__':
    root=Path(sys.argv[1])
    for name in sys.argv[2:]:
        for idx in ((0,1,2) if name in ('software','github') else (0,1)):member(root,name,idx)
