"""Read the public THGL trace and parse *data atoms only* from candidate files."""
from pathlib import Path
import numpy as np, hashlib, sys, pickletools, struct


def verify(p):
    hashes={s.split()[1]:s.split()[0] for s in Path(__file__).with_name('trace.sha256').read_text().splitlines() if s}
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==hashes[p.name]

def edges(root,name):
    p=root/('thgl-'+name+'_edgelist.csv')
    dst=p.with_suffix('.npy')
    if not dst.exists():
        verify(p)
        import polars as pl
        a=pl.read_csv(p,columns=[0,1,2,3]).cast(pl.Int32).to_numpy(order='c',writable=True)
        assert (a[1:,0]>=a[:-1,0]).all() and a.min()>=0
        # Replicate TGB csv_to_thg_data mapping by first occurrence, head then tail.
        x=a[:,1:3].ravel()
        positions=np.full(x.max()+1,len(x),dtype='i4')
        np.minimum.at(positions,x,np.arange(len(x),dtype='i4'))
        idmap=np.empty_like(positions)
        idmap[np.argsort(positions,kind='stable')]=np.arange(len(positions))
        a[:,1:3]=idmap[a[:,1:3]]
        print('mapping',len(positions),'identity',np.array_equal(idmap,np.arange(len(idmap))))
        np.save(dst,a)
    return np.load(dst,mmap_mode='r')

def test(a):
    t=a[:,0]
    return int(np.searchsorted(t,np.quantile(t,.85),side='right'))

def candidates(root,name,a):
    """The pinned data encodes keys as three int64 scalars and values as one little-endian
    i8 array. Read only SHORT_BINBYTES and BYTEARRAY8 using a disassembler. No unpickling."""
    p=root/('thgl-'+name+'_test_ns.pkl')
    dst=p.with_suffix('.npy')
    if not dst.exists():
        verify(p)
        lo=test(a)
        m={'github':20,'myket':20,'software':1000,'forum':100}[name]
        out=np.lib.format.open_memmap(p.with_suffix('.tmp'),mode='w+',shape=(len(a)-lo,m),dtype='i4')
        key=[];matched=0;seen=0
        table=a[lo:,[0,1,3]].copy(order='C')
        # Match each (time,source,relation) to every true destination for that key.
        # The order is checked first, then a sorted match handles repeats.
        order=np.lexsort(table.T[::-1])
        change=np.flatnonzero(np.r_[True,(table[order[1:]]!=table[order[:-1]]).any(1)])
        separate=np.r_[change,len(table)]
        unique=table[order[change]]
        observed=np.empty_like(unique)
        values=np.empty((len(change),m),'i4')
        with p.open('rb') as f:
            for op,arg,pos in pickletools.genops(f):
                if op.name=='SHORT_BINBYTES':
                    assert len(arg)==8
                    key.append(struct.unpack('<q',arg)[0])
                elif op.name=='BYTEARRAY8':
                    assert len(key)==3 and len(arg)==8*m,(pos,key,len(arg))
                    observed[seen]=key
                    y=np.frombuffer(arg,dtype='<i8')
                    values[seen]=y
                    seen+=1;key=[]
                    if seen%500000==0:print(name,'keys',seen,flush=True)
        assert seen==len(change) and not key
        perm=np.lexsort(observed.T[::-1])
        assert np.array_equal(observed[perm],unique)
        mapped=np.empty(len(order),'i4')
        mapped[order]=np.repeat(perm,np.diff(separate))
        for i in range(0,len(order),8192):
            j=min(i+8192,len(order))
            part=values[mapped[i:j]]
            matched+=(part==a[i+lo:j+lo,2,None]).sum()
            out[i:j]=part
        print('exact key match',seen,'test rows',len(order),'target among negatives',matched)
        assert matched==0
        out.flush();del out
        p.with_suffix('.tmp').replace(dst)
    return np.load(dst,mmap_mode='r')

if __name__=='__main__':
    root=Path(sys.argv[1])
    for name in sys.argv[2:]:
        a=edges(root,name);print(name,a.shape,test(a),a[test(a)])
        neg=candidates(root,name,a)
        print(name,neg.shape,neg.min(),neg.max())
