// Standalone exhaustive audit. Compile with c++ -O3 -std=c++17 full_v35.cpp -o full
// Physical qubit indices 0..5, bit 0 least significant. Checks 2H throughout.
#include <array>
#include <vector>
#include <iostream>
#include <utility>
#include <cstdlib>
using namespace std;
using ll=long long;
struct G {
    ll a=0,b=0;
    G operator*(G w)const{return {a*w.a-b*w.b,a*w.b+b*w.a};}
    void add(G w){a+=w.a;b+=w.b;}
    G neg()const{return {-a,-b};}
    G conj()const{return {a,-b};}
    bool live()const{return a||b;}
};
struct Term{int x,z;G h;}; // h times X^x Z^z
using Terms=vector<Term>;
int parity(int x){return __builtin_parity((unsigned)x);}
Terms model(){
    Terms t;
    auto put=[&](int c,int x,int z){
        G g{c,0};
        // Hermitian Pauli convention Y=iXZ
        for(int i=0;i<__builtin_popcount((unsigned)(x&z));++i)g={-g.b,g.a};
        t.push_back({x,z,g});
    };
    for(int i=0;i<4;i++)for(int j=0;j<i;j++)put(32,0,(1<<i)|(1<<j));
    for(int z:{16,32,48})put(32,0,z);
    put(-1,3,0);put(-1,3,3);        // -XX-YY
    put(-1,4,0);put(-1,4,32);       // -X2(1+Z5)
    put(-1,4,4);put(1,4,36);        // -Y2(1-Z5)
    put(-2,8,0);put(-4,24,0);       // -2X3-4X3X4
    put(-1,16,1);put(-1,16,2);      // -X4(Z0+Z1)
    return t;
}
G element(const Terms& t,int i,int j){
    G a;
    for(const Term& q:t)if(q.x==(i^j))a.add(parity(q.z&j)?q.h.neg():q.h);
    return a;
}
bool bad3(G p){return p.live() && (p.a>=0||p.b!=0);}
bool bad4(G p){return p.live() && (p.a<=0||p.b!=0);}
ll fast=0,tri=0,square_count=0,frames=0;
void verify(const Terms& t){
    ++frames;
    // Try triangles based at zero, with two masks from the diagonal terms.
    // Every edge value below includes ALL terms of the Hamiltonian.
    for(int p=0;p<9;p++)if(t[p].x)for(int q=0;q<p;q++)if(t[q].x && t[p].x!=t[q].x){
        int i=t[p].x,j=t[q].x;
        if(bad3(element(t,0,i)*element(t,i,j)*element(t,j,0))){++fast;return;}
    }
    G A[64][64]={};
    for(int j=0;j<64;j++)for(auto &q:t)if(q.x)
        A[j^q.x][j].add(parity(q.z&j)?q.h.neg():q.h);
    for(int i=0;i<64;i++)for(int j=0;j<i;j++)if(A[i][j].live())
        for(int k=0;k<j;k++)if(bad3(A[i][j]*A[j][k]*A[k][i])){++tri;return;}
    for(int i=0;i<64;i++)for(int j=0;j<i;j++)if(A[i][j].live())
        for(int k=0;k<i;k++)if(A[j][k].live())for(int l=0;l<j;l++)
            if(bad4(A[i][j]*A[j][k]*A[k][l]*A[l][i])){++square_count;return;}
    cerr<<"Unresolved frame "<<frames<<endl;exit(1);
}
int main(){
    for(int piv=0;piv<64;piv++){
        vector<pair<int,int>> freebits,form;
        for(int i=0;i<6;i++)if(piv>>i&1)for(int j=i;j<6;j++)
            ((piv>>j&1)?form:freebits).push_back({1<<i,1<<j});
        for(int a=0;a<(1<<freebits.size());++a){
            auto base=model();
            // Clear non-pivot columns of the row-reduced flip generators by CNOTs.
            for(int l=0;l<(int)freebits.size();l++)if(a>>l&1){
                auto [i,j]=freebits[l];
                for(auto& q:base){if(q.x&i)q.x^=j;if(q.z&j)q.z^=i;}
            }
            // Gray code enumerates all symmetric forms. S inverse differs from
            // S by a Z, so applying S on either toggle preserves completeness.
            auto t=base;
            for(int h=0;h<(1<<form.size());h++){
                if(h){
                    auto [i,j]=form[__builtin_ctz((unsigned)h)];
                    for(auto& q:t){
                        if(i==j){
                            if(q.x&i){q.h={-q.h.b,q.h.a};q.z^=i;}
                        }else{
                            if((q.x&i)&&(q.x&j))q.h=q.h.neg();
                            if(q.x&i)q.z^=j;
                            if(q.x&j)q.z^=i;
                        }
                    }
                }
                auto out=t;
                for(auto& q:out){ // Hadamards on all pivot qubits
                    if(parity(q.x&q.z&piv))q.h=q.h.neg();
                    int d=(q.x^q.z)&piv;q.x^=d;q.z^=d;
                }
                verify(out);
            }
        }
    }
    cout<<"Clifford bases "<<frames<<"\nFrustrated triangle "<<fast+tri
        <<"\nFrustrated square with no frustrated triangle "<<square_count<<"\n";
    if(frames!=4922775 || fast+tri+square_count!=frames)return 1;
    cout<<"All bases excluded.\n";
}
