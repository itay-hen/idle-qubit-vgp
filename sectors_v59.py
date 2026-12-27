"""Compute reduced components and cycle masks from the physical matrices.
Requires numpy and the supplied v34 and v35 model builders. Exact Gaussian
integer arithmetic in complex128, using only small integers and powers of two.
"""
import numpy as np
import verify_v34, direct_v35
if not __debug__:raise ValueError('Run without -O')
I=np.eye(2); X=I[::-1]; Z=np.diag([1,-1]); Y=1j*X@Z
P=[I,X,Z,Y]
names='IXZY'
eig={'X':X+Z,'Y':np.diag([1,1j])@(X+Z),'Z':I}
def vgp(H):
    # All nonzero off-diagonal amplitudes in these checks have a Gaussian unit phase.
    F={}
    for r in range(len(H)):
        if r in F:continue
        F[r]=1
        stack=[r]
        while stack:
            x=stack.pop()
            for y in np.flatnonzero(H[:,x]):
                if x==y:continue
                a=-H[y,x]; assert a.real==0 or a.imag==0
                q=F[x]*(int(np.sign(a.real))+1j*int(np.sign(a.imag)))
                if y in F:
                    if F[y]!=q:return False
                else:F[y]=q;stack.append(y)
    return True
def classify(H,groups,expect):
    assert np.array_equal(H,H.conj().T)
    n=len(H)//2
    adj=[[] for i in range(n)]
    for i in range(n):
        for j in range(n):
            h=H[2*j:2*j+2,2*i:2*i+2]
            live=[a for a,p in enumerate(P) if np.trace(p@h)!=0]
            if i==j:assert set(live)<={0}
            elif live:
                assert len(live)==1
                adj[i].append((j,live[0]))
    decoded={}
    for root in range(n):
        if root in decoded:continue
        tree={root:0};queue=[root];cycles={0}
        for i in queue:
            for j,p in adj[i]:
                if j not in tree:tree[j]=tree[i]^p;queue.append(j)
                cycles.add(tree[j]^tree[i]^p)
        assert len(cycles)<=2
        shape=names[max(cycles)]
        assert all(groups(i)==groups(root) for i in queue)
        for i in queue:decoded[i]=shape
        ix=[2*i+j for i in queue for j in (0,1)]
        h=H[np.ix_(ix,ix)]
        allowed=[]
        for axis,R in eig.items():
            U=np.kron(np.eye(len(queue)),R)
            if vgp(U.conj().T@h@U):allowed.append(axis)
        assert set(allowed)==set('XYZ')-{shape}
        print('sector',groups(root),'labels',len(queue),'cycle generator',shape,'VGP axes',''.join(allowed))
    assert decoded=={i:expect(groups(i)) for i in range(n)}
    assert all(not vgp((U:=np.kron(np.eye(n),R)).conj().T@H@U) for R in eig.values())
    B=np.eye(4)[:,[0,1,3,2]]@np.kron(X+Z,I)
    U=np.kron(np.eye(n),B)
    assert vgp(U.conj().T@np.kron(H,I)@U)
    print('All three fixed axes fail globally. Bell measurement passes.')
print('Five qubits')
groups=lambda i:0 if i<4 else 1+(i-4)//3 if i<13 else i
classify(verify_v34.model(),groups,lambda s:{1:'X',2:'Y',3:'Z'}.get(s,'I'))
print('Six qubits')
A,B=direct_v35.model()
idx=np.arange(64)
idx=idx^((idx&1)*14) # CNOT from 0 to 1,2,3; qubit 0 is least significant
H=(A+1j*B)[np.ix_(idx,idx)]
classify(H,lambda i:(i&1,i>>4),lambda ec:('X' if ec[1]==0 else 'Y') if ec[0] else 'Z')
print('Singleton counterexample')
H=np.zeros((8,8),complex)
for i,p in enumerate([X,Y,Z,I]):H[2*i:2*i+2,2*i:2*i+2]=p
assert vgp(H)
B=np.eye(4)[:,[0,1,3,2]]@np.kron(X+Z,I)
U=np.kron(np.eye(4),B)
assert vgp(U.conj().T@np.kron(H,I)@U)
print('Three incompatible lines, yet the computational basis and the Bell basis both pass.')
