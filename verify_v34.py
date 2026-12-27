"""An identity ancilla enables VGP. Run without -O with Python 3.10+ and NumPy.
All comparisons are exact. The code uses unnormalized Clifford columns so
that there are no irrational entries. Does not depend on the analytic proof.
"""
from itertools import combinations, product
from math import prod
from collections import Counter
import numpy as np

I = np.eye(2,dtype=complex)
X = I[::-1]
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1,-1])

def model():
    # Four flag bits, then the target bit (least significant).
    H = np.zeros((32,32),complex)
    def edge(a,b,P):
        H[2*a:2*a+2,2*b:2*b+2] = P
        H[2*b:2*b+2,2*a:2*a+2] = P.conj().T
    H[:2,:2] = 128*I
    for b in [1,2,3]: edge(0,b,I)
    for a,P in [(4,X),(7,Y),(10,Z)]:
        edge(a,a+1,I)
        edge(a+1,a+2,I)
        edge(a+2,a,P)
    assert np.array_equal(H,H.conj().T)
    return H

def assisted(H):
    # Append the ancilla last. CNOT from target to ancilla, then H on target.
    G = np.kron(X+Z,I) @ np.eye(4)[[0,1,3,2]]
    U = np.kron(np.eye(16),G)
    A = U @ np.kron(H,I) @ U.conj().T / 2
    assert np.array_equal(U@U.conj().T,2*np.eye(64))
    # Seek phases d such that A[v,u] d[v] = -|A[v,u]| d[u].
    d = np.zeros(64,complex)
    sizes = Counter()
    adj = A.copy()
    np.fill_diagonal(adj,0)
    for j in range(64):
        if d[j]: continue
        d[j]=1
        queue=[j]
        for u in queue:
            for v in np.flatnonzero(adj[:,u]):
                h=A[v,u]
                assert h in (1,-1,1j,-1j)
                if not d[v]:
                    d[v]=-h.conjugate()*d[u]
                    queue.append(int(v))
                assert h*d[v]==-d[u]
        sizes[len(queue)]+=1
    gauged=d[:,None]*A*d.conj()[None,:]
    assert np.array_equal(gauged,np.diag(A.diagonal())-abs(adj))
    assert sizes==Counter({1:12,4:4,6:6})
    print("Assisted VGP, components (size: count)",dict(sizes))
    print("Gauge exponents in powers of i, flag/target/ancilla order:")
    print(''.join(str([1,1j,-1,-1j].index(x)) for x in d))

def subspaces(n):
    # Add one independent generator, deduplicate by the whole binary subspace.
    layer={(0,):()}
    for k in range(n+1):
        yield k, layer
        new={}
        for space,gen in layer.items():
            for x in set(range(1<<n))-set(space):
                big=tuple(sorted(space+tuple(x^y for y in space)))
                new.setdefault(big,gen+(x,))
        layer=new

def frames(n):
    # Coset characters with quadratic stabilizer phases. A choice of a flip
    # space and a symmetric binary form uniquely specifies an unsigned basis.
    N=1<<n
    for k,layer in subspaces(n):
        t=np.arange(1<<k)
        bits=[(t>>j)&1 for j in range(k)]
        f=np.array(bits+[2*a*b for a,b in combinations(bits,2)],int).reshape(-1,len(t))
        coeff=(np.arange(1<<len(f))[:,None]>>np.arange(len(f)))&1
        phases=np.array([1,1j,-1,-1j])[(coeff@f)%4]
        W=np.array([[(-1)**int(x&y).bit_count() for x in t] for y in t])
        block=np.kron(np.eye(N>>k),W)
        for space,gen in layer.items():
            coord=t*0
            for x,b in zip(gen,bits): coord ^= x*b
            remaining=set(range(N))
            perm=[]
            while remaining:
                coset=coord^min(remaining)
                perm.extend(coset)
                remaining.difference_update(coset)
            r=(len({x>>1 for x in space})).bit_length()-1
            for start in range(0,len(phases),128):
                ph=phases[start:start+128]
                U=np.empty((len(ph),N,N),complex)
                U[:,perm,:]=np.tile(ph,(1,N>>k))[:,:,None]*block
                yield r,U

def verify(H):
    triples=np.array(list(combinations(range(32),3)))
    counts=Counter()
    for r,U in frames(5):
        A=U.conj().transpose(0,2,1)@H@U
        # A is an integer multiple of the normalized conjugate.
        # Each matrix entry has modulus at most sum(abs(H))=304.
        # All intermediate real and imaginary integers are exactly representable
        # in binary64, even for products of three entries.
        assert np.max(abs(A))<=304
        todo=np.arange(len(A))
        for chunk in np.array_split(triples,20):
            i,j,k=chunk.T
            B=A[todo]
            triangle=B[:,i,j]*B[:,j,k]*B[:,k,i]
            # Positive real part for the product of H entries violates VGP.
            todo=todo[~np.any(triangle.real>0,axis=1)]
            if not len(todo): break
        assert len(todo)==0, ("missing triangle",r,todo)
        counts[r]+=len(A)
    print("Unassisted bases with a frustrated triangle by flag rank",dict(sorted(counts.items())))
    assert sum(counts.values())==prod(2**j+1 for j in range(1,6))
    print("PASS:",sum(counts.values()),"of",sum(counts.values()),"unassisted bases fail VGP.")
if __name__=='__main__':
    H=model()
    assisted(H)
    verify(H)
