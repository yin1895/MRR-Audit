"""Fetch and strictly index official Software validation candidate lists, with no unpickling."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import argparse
import zlib
import struct
import pickletools
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from trace import edges, test
from fetch_trace import head, read
from batching import intervals

VAL = 'thgl-software_val_ns.pkl'
SHA256 = '8f3ad461aa2aa87970fd9189cf14fe6139e8fe07b1790fa12517324ba0a57d9e'
ROWS = 223469
WIDTH = 1000
INDEX = 752066454


def digest(p):
    with p.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def fetch(cache):
    dst = cache/VAL
    if not dst.is_file():
        name, start, crc, size, raw = head('software', INDEX)
        assert (name, start, crc, size, raw) == (VAL, 752066536, 3501229931, 740102500, 1804181243)
        step = 4 << 20
        def part(i):
            return read('software', i+start, min(step, size-i))
        decoder = zlib.decompressobj(-15)
        tmp = dst.with_suffix('.partial')
        value = 0
        with ThreadPoolExecutor(3) as pool, tmp.open('wb') as f:
            for j, block in enumerate(pool.map(part, range(0, size, step))):
                data = decoder.decompress(block)
                f.write(data)
                value = zlib.crc32(data, value)
                if j % 20 == 0:
                    print('validation member', j, f.tell(), flush=True)
        assert decoder.eof and not decoder.flush() and not decoder.unused_data
        assert tmp.stat().st_size == raw and value == crc
        tmp.replace(dst)
    h = digest(dst)
    print('member CRC and size checked on download, sha256', h, flush=True)
    assert h == SHA256, 'validation member identity'
    return dst


def layout(events):
    begin = int(np.searchsorted(events[:, 0], np.quantile(events[:, 0], .7), side='right'))
    end = test(events)
    assert (begin, end) == (1042866, 1266335) and end-begin == ROWS
    spans = [(int(x), int(y)) for x, y in intervals(begin, end, 600)]
    assert spans[0][0] == begin and spans[-1][1] == end
    assert all(x == y for (_, x), (y, _) in zip(spans, spans[1:]))
    return begin, end, spans


def match(events, cache, src):
    lo, hi, seq = layout(events)
    table = events[lo:hi, [0, 1, 3]].copy(order='C')
    order = np.lexsort(table.T[::-1])
    starts = np.flatnonzero(np.r_[True, (table[order[1:]] != table[order[:-1]]).any(1)])
    keys = table[order[starts]]
    values = np.empty((len(starts), WIDTH), dtype='i4')
    observed = np.empty_like(keys)
    key = []
    j = 0
    max_id = int(events[:, 1:3].max())
    with src.open('rb') as stream:
        for op, arg, pos in pickletools.genops(stream):
            if op.name == 'SHORT_BINBYTES':
                assert len(arg) == 8
                key.append(struct.unpack('<q', arg)[0])
            elif op.name == 'BYTEARRAY8':
                assert len(key) == 3 and len(arg) == 8*WIDTH, (pos, key, len(arg))
                observed[j] = key
                n = np.frombuffer(arg, dtype='<i8')
                assert 0 <= n.min() <= n.max() <= max_id
                values[j] = n
                j += 1
                key = []
    assert j == len(starts) and not key
    perm = np.lexsort(observed.T[::-1])
    assert np.array_equal(observed[perm], keys)
    ids = np.empty(len(order), dtype='i4')
    ids[order] = np.repeat(perm, np.diff(np.r_[starts, len(table)]))
    assert np.array_equal(observed[ids], table)
    tmp = src.with_suffix('.partial.npy')
    out = np.lib.format.open_memmap(tmp, mode='w+', shape=(ROWS, WIDTH), dtype='i4')
    duplicates = hits = 0
    for i in range(0, ROWS, 4096):
        stop = min(i+4096, ROWS)
        block = values[ids[i:stop]]
        hits += int((block == events[lo+i:lo+stop, 2, None]).sum())
        duplicates += int((np.diff(np.sort(block, axis=1), axis=1) == 0).any(1).sum())
        out[i:stop] = block
    assert hits == 0
    out.flush()
    del out
    tmp.replace(src.with_suffix('.npy'))
    return dict(validation_keys=j, events=ROWS, m=WIDTH, collisions=hits,
                queries_with_repeated_negative=duplicates, batches=len(seq), first=seq[0], last=seq[-1],
                raw=SHA256, array=digest(src.with_suffix('.npy')))


def load(cache):
    a = edges(cache, 'software')
    l, h, seq = layout(a)
    path = (cache/VAL).with_suffix('.npy')
    metadata = json.loads((HERE/'selection_inputs.txt').read_text(encoding='utf8'))
    assert digest(path) == metadata['array']
    z = np.load(path, allow_pickle=False, mmap_mode='r')
    assert z.shape == (h-l, WIDTH) and z.dtype == np.int32
    return a, z, seq


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=HERE)
    a = ap.parse_args()
    info = match(edges(a.cache, 'software'), a.cache, fetch(a.cache))
    print(info, flush=True)
    (a.out/'selection_inputs.txt').write_text(json.dumps(info, indent=2)+'\n', encoding='utf8')
