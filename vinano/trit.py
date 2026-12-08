"""Five balanced trits per byte, least significant trit first."""
import numpy as np

def pack(q):
    q=np.asarray(q)
    if not np.isin(q,[-1,0,1]).all():
        raise ValueError("Expected balanced trits")
    x=(q.reshape(-1).astype(np.int16)+1)
    x=np.pad(x,(0,(-len(x))%5),constant_values=1).reshape(-1,5)
    return (x@np.array([1,3,9,27,81],dtype=np.int16)).astype(np.uint8)

def unpack(data,n):
    data=np.asarray(data)
    if type(n) is not int or n<0 or data.dtype!=np.uint8 or data.ndim!=1 or len(data)!=(n+4)//5 or np.any(data>242):
        raise ValueError("Invalid packed trits")
    x=((data[:,None].astype(np.int16)//np.array([1,3,9,27,81]))%3-1).reshape(-1)
    if np.any(x[n:]!=0):
        raise ValueError("Invalid trit padding")
    return x[:n].astype(np.int8)
