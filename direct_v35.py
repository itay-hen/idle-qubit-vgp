"""Direct check for the six-spin example. Python >=3.10 and NumPy.
Run with assertions enabled. Index k denotes the bit of weight 2**k.
Integer real and imaginary parts are stored separately. No diagonalization.
"""
import numpy as np
from itertools import combinations, product
from collections import Counter
from math import prod,gcd
from functools import reduce
from operator import xor

def model():
    # Direct physical matrix for 2H, evaluated on each input bit string.
    i=np.arange(64)
    z=[1-2*((i>>k)&1) for k in range(6)]
    p,q,j,k,u,c=z
    d=sum(x*y for x,y in combinations(z[:4],2))+u+c+u*c
    A=np.diag(32*d).astype(np.int64)
    B=np.zeros_like(A)
    A[i^3,i] -= 1-p*q
    A[i^4,i] -= 1+c
    B[i^4,i] -= j*(1-c)
    A[i^8,i] -= 2
    A[i^24,i] -= 4
    A[i^16,i] -= p+q
    assert np.array_equal(A.T,A) and np.array_equal(B.T,-B)
    return A,B

def ray(a,b):
    a,b=int(a),int(b)
    h=gcd(a,b)
    return (a//h,b//h)
def mul(x,y):
    a,b=x
    c,d=y
    return a*c-b*d,a*d+b*c

def assisted(A,B):
    # CNOT fanout into 1,2,3,6 followed by H_0. Unnormalized by sqrt(2).
    i=np.arange(128)
    U=np.kron(np.eye(64,dtype=np.int64),np.array([[1,1],[1,-1]]))
    U=U[:,i^((i&1)*78)]
    def conjugate(M):
        P=U@np.kron(np.eye(2,dtype=np.int64),M)@U.T
        assert not (P%2).any()
        return P//2
    R,S=conjugate(A),conjugate(B)
    # Gauge D with D[v]*H[v,u]*conj(D[u]) = -abs(H[v,u]) for v != u.
    D=[None]*128
    sizes=[]
    for root in range(128):
        if D[root] is not None:continue
        D[root]=(1,0)
        visit=[root]
        for a in visit:
            nbr=[b for b in range(128) if a!=b and (R[b,a] or S[b,a])]
            assert len(nbr)==4
            for b in nbr:
                h=ray(-R[b,a],-S[b,a])
                if D[b] is None:
                    D[b]=mul(D[a],(h[0],-h[1]))
                    visit.append(b)
                assert mul(D[b],h)==D[a]
        sizes.append(len(visit))
    assert sizes==[16]*8
    print("Assisted component sizes:",sizes)
    phases=[(1,0),(0,1),(-1,0),(0,-1)]
    for i in range(128):
        t=[(i>>q)&1 for q in range(7)]
        exp=2*t[0]*t[1]*t[6]-t[5]*(t[2]^(t[1]*t[6]))
        assert D[i]==phases[exp%4]
    print("D exponents (powers of i, in ascending index order):")
    print(''.join(str(phases.index(d)) for d in D))

def remaining_spaces():
    # t -> (t1+t0,t2+t0,t3+t0 ; t4,t5), over F2, has kernel {0,15}.
    # Choose projected spaces R using section t0=0. Only projections of
    # rank at most one on each side are needed after the triangle lemma.
    for x in range(0,16,2):
        for y in (0,16,32,48):
            if x==y==0: choices=[()]
            elif not x or not y: choices=[(x|y,)]
            else: choices=[(x|y,),(x,y)]
            for R in choices:
                yield R+(15,)
                for w in product([0,15],repeat=len(R)):
                    yield tuple(a^b for a,b in zip(R,w))

def columns(T):
    # One basis per symmetric binary form, via Fourier characters on each coset.
    k=len(T)
    bits=np.array(list(product([0,1],repeat=k)),dtype=np.int64)
    shifts=[reduce(xor,(p for p,b in zip(T,t) if b),0) for t in bits]
    remaining=set(range(64))
    order=[]
    while remaining:
        group=[min(remaining)^s for s in shifts]
        order+=group
        remaining.difference_update(group)
    W=np.kron(np.eye(64>>k,dtype=np.int64),(-1)**(bits@bits.T))
    forms=list(bits.T)+[2*u*v for u,v in combinations(bits.T,2)]
    for signs in product((0,1),repeat=len(forms)):
        f=sum((x*v for x,v in zip(signs,forms)),np.zeros(1<<k,dtype=np.int64))
        f=np.tile(f,64>>k)%4
        R=np.empty_like(W)
        S=np.empty_like(W)
        R[order]=np.array([1,0,-1,0])[f,None]*W
        S[order]=np.array([0,1,0,-1])[f,None]*W
        yield R,S

def short_cycle(A,B):
    # Check directed paths i -> j -> k against a direct step and against
    # one another. Disagreement gives a frustrated triangle or square.
    adj=[{int(j):ray(-A[j,i],-B[j,i]) for j in np.flatnonzero(A[:,i]|B[:,i]) if j!=i}
         for i in range(64)]
    square=False
    for i in range(64):
        seen={}
        for j,h in adj[i].items():
            for k,g in adj[j].items():
                if k<=i:continue
                w=ray(*mul(g,h))
                if k in adj[i] and adj[i][k]!=w:return 3
                if k in seen and seen[k]!=w:square=True
                seen[k]=w
    if square:return 4
    raise AssertionError("No short witness found")

def direct(A,B):
    counts=Counter()
    spaces=list(remaining_spaces())
    for T in spaces:
        for R,S in columns(T):
            # Integer multiple 2**len(T) of the conjugate of 2H.
            E=A@R-B@S
            F=B@R+A@S
            counts[short_cycle(R.T@E+S.T@F, R.T@F-S.T@E)]+=1
    total=prod(1+(1<<i) for i in range(1,7))
    print("Remaining flip spaces:",len(spaces))
    print("Direct basis checks:",sum(counts.values()),dict(counts))
    print("Excluded by triangle lemma:",total-sum(counts.values()))
    assert counts=={3:2301,4:90}
    print("All",total,"unassisted bases excluded.")

if __name__=='__main__':
    A,B=model()
    assisted(A,B)
    direct(A,B)
