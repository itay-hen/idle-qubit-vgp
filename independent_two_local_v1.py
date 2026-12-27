import numpy as np, itertools, collections
n=6;N=64
X=np.array([[0,1],[1,0]],complex);Z=np.diag([1,-1]).astype(complex);I2=np.eye(2,dtype=complex);Y=1j*X@Z
def op(d,nq=n):
    m=np.eye(1,dtype=complex)
    for q in range(nq): m=np.kron(m,d.get(q,I2))
    return m
Dg=sum(op({i:Z,j:Z}) for i in range(4) for j in range(i+1,4))+op({4:Z})+op({5:Z})+op({4:Z,5:Z})
H=16*Dg-(op({0:X,1:X})+op({0:Y,1:Y}))/2-(op({2:X})+op({2:X,5:Z})+op({2:Y})-op({2:Y,5:Z}))/2-op({3:X})-2*op({3:X,4:X})-(op({0:Z,4:X})+op({1:Z,4:X}))/2
assert np.allclose(H,H.conj().T)
def vgp(Hb,tol=1e-9):
    M=len(Hb);A=np.abs(Hb)>tol;np.fill_diagonal(A,False);g=np.zeros(M,complex)
    for r in range(M):
        if g[r]!=0: continue
        g[r]=1;st=[r]
        while st:
            u=st.pop()
            for v in np.nonzero(A[:,u])[0]:
                if g[v]==0: g[v]=g[u]*(-Hb[v,u])/abs(Hb[v,u]);st.append(v)
    W=(np.conj(g)[:,None]*(-Hb)*g[None,:])[A]
    return bool(np.all(W.real>0) and np.all(np.abs(W.imag)<1e-7))
def cnot(c,t,nq):
    M=np.zeros((2**nq,2**nq),complex)
    for i in range(2**nq):
        j=i^(((i>>(nq-1-c))&1)<<(nq-1-t));M[j,i]=1
    return M
# --- v35 assisted Clifford
H7=np.kron(H,I2);U=np.eye(128,dtype=complex)
for t in (1,2,3,6): U=cnot(0,t,7)@U
Hd=(X+Z)/np.sqrt(2);U=op({0:Hd},7)@U
print('v35 assisted VGP:',vgp(U@H7@U.conj().T))
# --- v59 reduction: CNOT 0->1,2,3 only; spin = qubit 0, labels = qubits 1..5
U3=cnot(0,3,6)@cnot(0,2,6)@cnot(0,1,6);Hp=U3@H@U3.conj().T
T4=Hp.reshape(2,32,2,32)  # [spin', label', spin, label]
paul=[I2,X,Y,Z];pv=[(0,0),(1,0),(1,1),(0,1)]
edges=collections.defaultdict(list);single=True;diag_scalar=True
for s in range(32):
    for t in range(32):
        B=T4[:,t,:,s]
        cs=[np.trace(P.conj().T@B)/2 for P in paul]
        nz=[k for k in range(4) if abs(cs[k])>1e-12]
        if s==t:
            if any(k!=0 for k in nz): diag_scalar=False
            continue
        if len(nz)>1: single=False
        for k in nz: edges[s].append((t,pv[k]))
print('diag blocks scalar:',diag_scalar,' offdiag blocks single Pauli:',single)
seen={};comps=[]
for r in range(32):
    if r in seen: continue
    seen[r]=(0,0);st=[r];C=[r];S=set()
    while st:
        u=st.pop()
        for v,p in edges[u]:
            q=(seen[u][0]^p[0],seen[u][1]^p[1])
            if v not in seen: seen[v]=q;st.append(v);C.append(v)
            elif seen[v]!=q: S.add((seen[v][0]^q[0],seen[v][1]^q[1]))
    comps.append((C,S))
nm={(1,0):'X',(1,1):'Y',(0,1):'Z'}
Sd=1j**0*np.diag([1,1j]);bas={'Z':I2,'X':Hd,'Y':np.diag([1,1j])@Hd}
for C,S in comps:
    e=(C[0]>>4)&1;c=C[0]&1   # label bits ordered sites 1..5
    assert all(((s>>4)&1,s&1)==(e,c) for s in C)
    ax=[]
    for a,V1 in bas.items():
        idx=[sp*32+s for s in C for sp in (0,1)]
        V=np.kron(V1,np.eye(32));Hb=(V.conj().T@Hp@V)[np.ix_(idx,idx)]
        if vgp(Hb): ax.append(a)
    print('(e,c)=',(e,c),'size',len(C),'S=<%s>'%','.join(nm[p] for p in S),'VGP axes',ax)
# --- independent exclusion: lemma + remaining bases
def span(vs):
    s={0}
    for v in vs: s|={a^v for a in s}
    return frozenset(s)
subs={frozenset({0})};fr=[frozenset({0})]
while fr:
    nf=[]
    for S in fr:
        for v in range(1,64):
            if v not in S:
                T=frozenset(S|{a^v for a in S})
                if T not in subs: subs.add(T);nf.append(T)
    fr=nf
print('subspaces',len(subs))
bit=lambda t,q:(t>>(5-q))&1
def rank(vs):
    vs=[v for v in set(vs) if v];r=0
    while vs:
        p=vs.pop();r+=1;hb=p.bit_length()-1
        vs=[v^p if (v>>hb)&1 else v for v in vs];vs=[v for v in set(vs) if v]
    return r
def basis(T):
    b=[];s={0}
    for v in sorted(T):
        if v not in s: b.append(v);s|={a^v for a in s}
    return b
def pauli(x,z):
    m=np.eye(1,dtype=complex)
    for q in range(6): m=np.kron(m,[[I2,Z],[X,Y]][bit(x,q)][bit(z,q)])
    return m
dot=lambda a,b:bin(a&b).count('1')&1
tot=0;kept=0;nv=0;nT=0
for T in subs:
    xs=basis(T);m=len(xs);tot+=2**(m*(m+1)//2)
    r1=rank([(bit(t,1)^bit(t,0))*4+(bit(t,2)^bit(t,0))*2+(bit(t,3)^bit(t,0)) for t in T])
    r2=rank([bit(t,4)*2+bit(t,5) for t in T])
    if r1>=2 or r2>=2: continue
    nT+=1
    perp=[w for w in range(64) if all(dot(w,t)==0 for t in T)];pb=basis(perp)
    pairs=[(i,j) for i in range(m) for j in range(i,m)]
    for bits in itertools.product((0,1),repeat=len(pairs)):
        M=np.zeros((m,m),int)
        for (i,j),b in zip(pairs,bits): M[i,j]=M[j,i]=b
        gens=[(0,w) for w in pb]
        for i in range(m):
            z=next(z for z in range(64) if all(dot(xs[j],z)==M[i,j] for j in range(m)))
            gens.append((xs[i],z))
        assert len(gens)==6
        K=sum((2.0**k)*pauli(x,z) for k,(x,z) in enumerate(gens))
        assert np.allclose(K,K.conj().T)
        w,V=np.linalg.eigh(K);assert np.min(np.diff(w))>0.5
        kept+=1
        if vgp(V.conj().T@H@V): nv+=1
print('total bases',tot,' spaces left',nT,' bases checked',kept,' VGP among them',nv)
