"""Complete official split and normalisation. Training batches never consume test labels."""
from pathlib import Path
import gzip,struct,hashlib
import numpy as np
DATA_SEED=20260910
FILES={
    'train_images':('train-images-idx3-ubyte.gz','f68b3c2dcbeaaa9fbdd348bbdeb94873'),
    'train_labels':('train-labels-idx1-ubyte.gz','d53e105ee54ea40749a09fcbcd1e9432'),
    'test_images':('t10k-images-idx3-ubyte.gz','9fb629c4189551a2d022fa330f9573f3'),
    'test_labels':('t10k-labels-idx1-ubyte.gz','ec29112dd5afa0611ce80d1b7f02629c')}
def digest(x):
    return hashlib.sha256(x.astype(x.dtype.newbyteorder('<'),copy=False).tobytes(order='C')).hexdigest()
def order():
    train,test=np.random.SeedSequence(DATA_SEED).spawn(2)
    return tuple(np.random.Generator(np.random.PCG64(s)).permutation(n).astype(np.int64)
                 for s,n in ((train,60000),(test,10000)))
def load(folder,kind,permutation):
    name,h=FILES[kind]
    data=(Path(folder)/name).read_bytes()
    if hashlib.md5(data).hexdigest()!=h:raise ValueError('source archive mismatch '+name)
    buf=gzip.decompress(data)
    n=60000 if kind.startswith('train_')else 10000
    if not np.array_equal(np.sort(permutation),np.arange(n)):raise ValueError('source order')
    images=kind.endswith('_images')
    header=(2051,n,28,28)if images else(2049,n)
    start=len(header)*4
    if struct.unpack('>'+str(len(header))+'I',buf[:start])!=header:raise ValueError('IDX header')
    x=np.frombuffer(buf,np.uint8,offset=start).reshape((n,28,28)if images else (n,))[permutation]
    if images:x=x.astype(np.float32)/np.float32(255)
    elif x.max()>9:raise ValueError('invalid digit')
    return x
