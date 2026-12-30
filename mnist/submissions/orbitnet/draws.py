"""Sutro MNIST-medium draw schedule and area pooling, compatible with the current data.py."""
import gzip,hashlib,struct
from pathlib import Path
import numpy as np
SEEDS=tuple(range(20261230301,20261230312))
RAW={'train-images-idx3-ubyte.gz':'440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
     'train-labels-idx1-ubyte.gz':'3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c'}
def digest(x):
    return hashlib.sha256(x.astype(x.dtype.newbyteorder('<'),copy=False).tobytes(order='C')).hexdigest()
def indices(seed):
    state=np.random.SeedSequence(seed).spawn(2)[0]
    return np.random.Generator(np.random.PCG64(state)).permutation(60000).astype(np.int64)[:20000]
def raw(root):
    data=[]
    for name,checksum in RAW.items():
        blob=(Path(root)/name).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=checksum:
            raise ValueError("source checksum mismatch: "+name)
        data.append(gzip.decompress(blob))
    x,y=data
    if struct.unpack('>4I',x[:16])!=(2051,60000,28,28) or struct.unpack('>2I',y[:8])!=(2049,60000):
        raise ValueError('unexpected IDX data')
    return np.frombuffer(x,np.uint8,offset=16).reshape(60000,28,28),np.frombuffer(y,np.uint8,offset=8).reshape(60000)
def reduce_area(images):
    # Scale each of the 28 source intervals and nine target intervals by nine.
    # A target bin spans 28 integer units in this coordinate system.
    a=9*np.arange(28)
    b=28*np.arange(9)[:,None]
    weights=np.maximum(0,np.minimum(a+9,b+28)-np.maximum(a,b)).astype(np.float32)/np.float32(28)
    normalized=images.astype(np.float32)/np.float32(255)
    return np.ascontiguousarray((weights @ normalized @ weights.T).reshape(-1,81)).clip(0,1)
