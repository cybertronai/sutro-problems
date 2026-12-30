"""Skyline Six: a data-independent v4 trace generator for one MNIST-small run.

Instruction records are six little-endian signed 32-bit integers:
opcode, column, destination, source A (or immediate), source B, source C.
Only row-zero processors participate. Every operand is a global address.
"""
from array import array
from pathlib import Path
import sys

OPS = ('set', 'copy', 'add', 'sub', 'mul', 'div', 'eq', 'gt', 'select', 'recv', 'send')
KEY = {name:i for i,name in enumerate(OPS)}
PORTS, STRIDE, DIM = 250, 512, 6
BANKS = tuple(range(4, PORTS, 10))
ROOT = BANKS[len(BANKS)//2]
# 76 input slots, 4 outputs, integer constants, temporary slots, and ten triangles.
OUT, K, EPS, T, Z, MON, A = 76, 80, 100, 104, 120, 128, 200
ZERO, ONE, TWO, THREE, EIGHT, SCALE, LARGE = K, K+1, K+2, K+3, K+8, K+12, K+13
PAIRS = [(i,j) for i in range(DIM+1) for j in range(i,DIM+1)]
SIZE = len(PAIRS)
def matrix(i,j):
    return PAIRS.index((min(i,j), max(i,j)))
COUNT = matrix(DIM,DIM)

def col(i):
    return i*STRIDE

def input_cell(n):
    return col(n%PORTS)+n//PORTS

def bank(sample):
    # Median port of the nine image words, rounded to a nearby compute bank.
    mid=sorted((sample*9+k)%PORTS for k in range(9))[4]
    return BANKS[mid//10]

class Program:
    def __init__(self):
        self.words = array('i')
        self.column = 0

    def put(self,op,d,a=0,b=0,c=0):
        p = self.column
        self.words.extend((KEY[op], p, d, a, b, c))

    def local(self,op,d,a=0,b=0,c=0):
        p = col(self.column)
        self.put(op,p+d,a if op=='set' else p+a,p+b,p+c)

    def init(self,i):
        self.column = i
        op = self.local
        for k in range(13):
            op('set', K+k, k)
        op('set', LARGE, 64)
        op('div', EPS, ONE, LARGE)
        for k in range(A,A+10*SIZE):
            op('set', k, 0)

    def features(self,sample):
        self.column = bank(sample)
        p = col(self.column)
        op = self.local
        # g(x)=u+u/(u+1/64), u=12x. Consume each spatially striped pixel once.
        for k in range(9):
            self.put('mul',p+T+k,input_cell(sample*9+k),p+SCALE)
            op('add',T+9,T+k,EPS)
            op('div',T+9,T+k,T+9)
            op('add',T+k,T+k,T+9)
        for j,(u,v) in enumerate([(0,3),(2,5),(6,3),(8,5)]):
            op('sub',Z+j,T+u,T+v)
        op('add',T+9,T+3,T+5)
        op('mul',T+10,T+4,THREE)
        op('sub',T+9,T+9,T+10)
        op('div',T+9,T+9,EIGHT)
        op('add',Z+4,T+1,T+9)
        op('add',Z+5,T+7,T+9)

    def train(self,sample):
        self.features(sample)
        p = col(self.column)
        op = self.local
        self.put('copy',p+T,input_cell(18000+sample))
        # Mask six entries once per class. The right vector is shared.
        for k in range(10):
            dest = A+k*SIZE
            op('eq',T+1,T,K+k)
            op('add',dest+COUNT,dest+COUNT,T+1)
            for i in range(DIM):
                op('mul',T+2,T+1,Z+i)
                d = dest+matrix(i,DIM)
                op('add',d,d,T+2)
                for j in range(i,DIM):
                    d = dest+matrix(i,j)
                    op('mul',T+3,T+2,Z+j)
                    op('add',d,d,T+3)

    def combine(self,broadcast=False):
        mid = len(BANKS)//2
        edges = [(i,i+1) for i in range(mid)]+[(i,i-1) for i in range(2*mid,mid,-1)]
        if broadcast:
            edges = [(j,i) for i,j in reversed(edges)]
        for i,j in edges:
            self.column = BANKS[j]
            src,dst = col(BANKS[i])+A,col(BANKS[j])+A
            for k in range((9 if broadcast else 10)*SIZE):
                if broadcast:
                    self.put('copy',dst+k,src+k)
                else:
                    self.put('add',dst+k,dst+k,src+k)

    def log_pivot(self,at):
        # Scale a pivot into [1,2) by powers of two. A fifth-order odd polynomial
        # in (p-1)/(p+1), plus a multiple of ln(2), gives the log-volume term.
        op = self.local
        op('copy',T,at)
        op('set',T+1,0)
        for _ in range(7):
            op('gt',T+2,ONE,T)
            op('mul',T+3,T,TWO)
            op('select',T,T+2,T+3,T)
            op('sub',T+1,T+1,T+2)
            op('gt',T+2,T,TWO)
            op('div',T+3,T,TWO)
            op('select',T,T+2,T+3,T)
            op('add',T+1,T+1,T+2)
        op('mul',T+1,T+1,EPS+1)
        op('sub',T+2,T,ONE)
        op('add',T+3,T,ONE)
        op('div',T+2,T+2,T+3)
        op('mul',T+3,T+2,T+2)
        op('div',T+4,T+3,K+5)
        op('add',T+4,T+4,EPS+2)
        op('mul',T+4,T+4,T+3)
        op('add',T+4,T+4,ONE)
        op('mul',T+4,T+4,T+2)
        op('mul',T+4,T+4,TWO)
        op('add',T+4,T+4,T+1)
        op('add',T+5,T+5,T+4)

    def fit(self):
        self.column = ROOT
        op = self.local
        op('set',T,6931472)
        op('set',T+1,10000000)
        op('div',EPS+1,T,T+1)
        op('div',EPS+2,ONE,THREE)
        for k in range(10):
            start = A+k*SIZE
            def cell(i,j):
                return start+matrix(i,j)
            # Use an affine coordinate. Sweep it first to center second moments.
            op('gt',T+7,start+COUNT,ZERO)
            op('select',T+8,T+7,start+COUNT,ONE)
            for j in range(COUNT):
                op('div',start+j,start+j,T+8)
            op('set',start+COUNT,1)
            for i in range(DIM):
                op('add',cell(i,i),cell(i,i),EPS)
            op('set',T+5,0)
            for r in [DIM,*range(DIM)]:
                if r!=DIM:
                    self.log_pivot(cell(r,r))
                for i in range(DIM+1):
                    if i!=r:
                        op('div',Z+i,cell(i,r),cell(r,r))
                for i,j in PAIRS:
                    if i!=r and j!=r:
                        op('mul',T+6,Z+i,cell(r,j))
                        op('sub',cell(i,j),cell(i,j),T+6)
                for i in range(DIM+1):
                    if i!=r:
                        op('copy',cell(i,r),Z+i)
                op('div',T+6,ONE,cell(r,r))
                op('sub',cell(r,r),ZERO,T+6)
            op('sub',start+COUNT,start+COUNT,T+5)
            # A missing class is never preferred. This guard does not branch.
            op('set',T+9,-10000000)
            op('select',start+COUNT,T+7,start+COUNT,T+9)
        # Use class 9 as a shared zero reference to avoid one dot product.
        for k in range(9):
            for idx,(i,j) in enumerate(PAIRS):
                d = A+k*SIZE+idx
                op('sub',d,d,A+9*SIZE+idx)
                if i!=j:
                    op('mul',d,d,TWO)

    def predict(self,sample):
        self.features(1000+sample)
        p = col(self.column)
        op = self.local
        for i,(u,v) in enumerate(PAIRS[:-1]):
            if v!=DIM:
                op('mul',MON+i,Z+u,Z+v)
        op('set',T+3,0)
        op('set',T+4,9)
        for k in range(8,-1,-1):
            base = A+k*SIZE
            score = base+COUNT
            for idx,(u,v) in enumerate(PAIRS[:-1]):
                op('mul',T,Z+u if v==DIM else MON+idx,base+idx)
                op('add',T+1,score,T)
                score = T+1
            op('gt',T+2,T+3,T+1)
            op('select',T+3,T+2,T+3,T+1)
            op('select',T+4,T+2,T+4,K+k)
        self.put('copy',col(sample%PORTS)+OUT+sample//PORTS,p+T+4)

    def emit(self):
        for n in range(19000):
            self.column=n%PORTS
            self.put('recv',input_cell(n))
        for i in BANKS:
            self.init(i)
        for t in range(1000):
            self.train(t)
        self.combine()
        self.fit()
        self.combine(broadcast=True)
        for t in range(1000):
            self.predict(t)
        for t in range(1000):
            self.column=t%PORTS
            self.put('send',0,col(self.column)+OUT+t//PORTS)
        if self.words.itemsize!=4:
            raise RuntimeError('32-bit C int required')
        if sys.byteorder!='little':
            self.words.byteswap()
        return self.words.tobytes()

if __name__=='__main__':
    Path(sys.argv[1]).write_bytes(Program().emit())
