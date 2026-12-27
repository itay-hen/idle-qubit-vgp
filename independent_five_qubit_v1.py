import numpy as np, itertools, collections, sys
n=5
X=np.array([[0,1],[1,0]],complex);Z=np.diag([1,-1]).astype(complex);I2=np.eye(2,dtype=complex);Y=1j*X@Z
def E(s,t):
    m=np.zeros((16,16),complex);m[s,t]=1;m[t,s]=1;return m
H=128*np.kron(np.diag([1]+[0]*15),I2).astype(complex)
for j in (1,2,3): H+=np.kron(E(0,j),I2)
for a,P in ((4,X),(7,Y),(10,Z)):
    H+=np.kron(E(a,a+1)+E(a+1,a+2),I2)
    m=np.zeros((16,16),complex);m[a+2,a]=1
    H+=np.kron(m,P)+np.kron(m.T,P.conj().T)
assert np.allclose(H,H.conj().T)
def vgp(Hb,tol=1e-9):
    N=len(Hb);A=np.abs(Hb)>tol;np.fill_diagonal(A,False)
    g=np.zeros(N,complex)
    for r in range(N):
        if g[r]!=0: continue
        g[r]=1;st=[r]
        while st:
            u=st.pop()
            for v in np.nonzero(A[:,u])[0]:
                if g[v]==0:
                    g[v]=g[u]*(-Hb[v,u])/abs(Hb[v,u]);st.append(v)
    M=np.conj(g)[:,None]*(-Hb)*g[None,:]
    M=M[A]
    return bool(np.all(M.real>0) and np.all(np.abs(M.imag)<1e-7))
def pauli(v,nq):  # v=(x bits, z bits) qubit0 = most significant (label first)
    x=[(v>>(2*nq-1-j))&1 for j in range(nq)];z=[(v>>(nq-1-j))&1 for j in range(nq)]
    M=np.eye(1,dtype=complex)
    for a,b in zip(x,z):
        M=np.kron(M,[[I2,Z],[X,Y]][a][b])
    return M
def rref(vs):
    vs=list(vs);out=[]
    for bit in range(2*n-1,-1,-1):
        p=None
        for i,v in enumerate(vs):
            if (v>>bit)&1: p=i;break
        if p is None: continue
        pv=vs.pop(p)
        vs=[v^pv if (v>>bit)&1 else v for v in vs]
        out=[o^pv if (o>>bit)&1 else o for o in out]
        out.append(pv)
    return tuple(sorted(out,reverse=True))
def xb(v,j): return (v>>(2*n-1-j))&1
def zb(v,j): return (v>>(n-1-j))&1
def setb(v,pos,val):
    return (v&~(1<<pos))|(val<<pos)
def gH(v,j):
    a,b=xb(v,j),zb(v,j);v=setb(v,2*n-1-j,b);return setb(v,n-1-j,a)
def gS(v,j): return setb(v,n-1-j,zb(v,j)^xb(v,j))
def gC(v,c,t):
    v=setb(v,2*n-1-t,xb(v,t)^xb(v,c));return setb(v,n-1-c,zb(v,c)^zb(v,t))
gens=[lambda v,j=j:gH(v,j) for j in range(n)]+[lambda v,j=j:gS(v,j) for j in range(n)]+[lambda v,c=c,t=t:gC(v,c,t) for c in range(n) for t in range(n) if c!=t]
start=rref([1<<j for j in range(n)])
seen={start};q=[start]
while q:
    L=q.pop()
    for g in gens:
        M=rref([g(v) for v in L])
        if M not in seen: seen.add(M);q.append(M)
print('Lagrangians',len(seen))
cache={}
def P(v):
    if v not in cache: cache[v]=pauli(v,n)
    return cache[v]
cnt=collections.Counter();bad=collections.Counter()
for L in seen:
    # r = rank of label x-part
    masks=[(v>>(2*n-4))&0xF for v in L]   # top 4 x bits
    r=len(rref([m for m in masks if m])) if any(masks) else 0
    M=sum((2.0**k)*P(v) for k,v in enumerate(L))
    w,V=np.linalg.eigh(M)
    assert np.min(np.diff(w))>0.5
    Hb=V.conj().T@H@V
    cnt[r]+=1
    if vgp(Hb): bad[r]+=1
print('counts by r',sorted(cnt.items()));print('VGP bases by r',dict(bad))
# assisted
cn=np.zeros((4,4),complex)
for a in range(2):
    for b in range(2): cn[a*2+(a^b),a*2+b]=1
Hd=np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
U=np.kron(Hd,I2)@cn      # CNOT then H on spin ; basis kets = U^dag |comp>
V=np.kron(np.eye(16),U.conj().T)
H6=np.kron(H,I2)
Hb=V.conj().T@H6@V
print('assisted VGP',vgp(Hb))
A=np.abs(Hb)>1e-9;np.fill_diagonal(A,False)
import scipy.sparse.csgraph as cg, scipy.sparse as sp
nc,lab=cg.connected_components(sp.csr_matrix(A))
comp=collections.Counter()
for c in range(nc):
    idx=np.nonzero(lab==c)[0];e=A[np.ix_(idx,idx)].sum()//2
    comp[(len(idx),int(e))]+=1
print('components (verts,edges):count',dict(comp))
print('min eig H',np.linalg.eigvalsh(H)[:3])
