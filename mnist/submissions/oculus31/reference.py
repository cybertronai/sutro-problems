"""Separate statistical specification. No affine representation or tape interpreter."""
import numpy as np
F=np.float32

def encode(images):
    x=images.reshape(-1,9,9)
    # The first and last used scanlines have three positions. The middle five have five.
    z=np.concatenate([x[:,1,3:6],x[:,2:7,2:7].reshape(len(x),25),x[:,7,3:6]],axis=1)
    return z/(z+F(.02))+F(1.5)*z/(z+F(.25))+F(3)*z

def log32(x):
    x=F(x)
    a=F(0)
    for _ in range(24):
        if x<F(.5):
            x*=F(2)
            a-=F(np.log(2.))
        elif x>F(2):
            x*=F(.5)
            a+=F(np.log(2.))
    z=(x-F(1))/(x+F(1))
    p=z
    series=z
    for i in range(3,14,2):
        p=p*(z*z)
        series+=p/F(i)
    return a+F(2)*series

def predict(train,labels,query):
    train=encode(train)
    query=encode(query)
    vals=[]
    for group in range(10):
        x=train[labels==group]
        if not len(x):
            vals.append(np.full(len(query),F(1e20)))
            continue
        n=F(len(x))
        mean=x.cumsum(0)[-1]/n
        scatter=np.zeros((31,31),dtype='f')
        for row in x:
            scatter+=np.outer(row,row)
        cov=scatter/n-np.outer(mean,mean)
        trace=cov.diagonal().cumsum()[-1]
        cov.flat[::32]+=trace*F(.05/31)+F(.0001)
        # Eliminate all trailing elements with a rank-one step. The resulting
        # score equals a Mahalanobis distance plus the log volume and prior terms.
        z=query-mean
        bias=F(-2)*log32(n)
        terms=[]
        for i in range(31):
            d=cov[i,i]
            assert d>0
            beta=cov[i+1:,i]/d
            bias+=log32(d)
            cov[i+1:,i+1:]-=np.outer(cov[i+1:,i],beta)
            terms.append(z[:,i]**2*(F(1)/d))
            z[:,i+1:]-=z[:,i:i+1]*beta
        score=np.full(len(z),bias,dtype='f')
        for term in terms:
            score+=term
        vals.append(score)
    return np.argmin(np.stack(vals),axis=0)
