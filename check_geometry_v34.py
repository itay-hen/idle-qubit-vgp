"""Independent finite checks of the symplectic ingredients of the lower bound.
Pure Python 3.10+. The proof itself does not require enumeration.
"""
from math import prod
def lagrangians(b):
    n=2**(2*b)
    def flip(u):
        return ((u>>b)|(u<<b)) % n
    comm=[{v for v in range(1,n) if (v&flip(u)).bit_count()%2==0} for u in range(n)]
    spaces={(0,)}
    for _ in range(b):
        more=set()
        for S in spaces:
            candidates=set.intersection(*(comm[u] for u in S)).difference(S)
            for v in candidates:
                more.add(tuple(sorted(S+tuple(v^x for x in S))))
        spaces=more
    assert len(spaces)==prod(1+(1<<i) for i in range(1,b+1))
    return [sum(1<<p for p in S if p) for S in sorted(spaces)]
def main():
    for b in range(1,5):
        L=lagrangians(b)
        trans=[sum(1<<j for j,B in enumerate(L) if not A&B) for A in L]
        assert all(t.bit_count()==2**(b*(b+1)//2) for t in trans)
        assert all(a&c for a in trans for c in trans)
        print('b =',b,':',len(L),'maximal commuting spaces,',len(L)**2,
              'ordered pairs have a common transverse space')
        if b==2:
            # For single flag components meeting the measurement space,
            # even a maximal commuting space leaves at most one flip bit.
            for A in L:
                for B in L:
                    if A&B:
                        assert (A.bit_count()+1)//((A&B).bit_count()+1)<=2
if __name__=='__main__': main()
