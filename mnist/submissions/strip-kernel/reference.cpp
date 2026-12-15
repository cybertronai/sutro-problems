// Independent direct dual updates. A complete block of similarities is
// materialized on the host for testing only. No generated program is used.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>

using namespace std;
constexpr int N=10000, C=10, D=49, B=40;
using Features=array<float,D>;
using Coeff=array<float,C>;
using Row=array<float,B>;

int main(int argc, char** argv) {
    static_assert(sizeof(float)==4 && endian::native==endian::little);
    if (argc!=4) return 1;
    ifstream file(argv[1],ios::binary);
    ofstream out(argv[2],ios::binary), audit(argv[3],ios::binary);
    vector<Features> X(2*N);
    vector<float> norm(2*N);
    vector<uint32_t> label(N);
    vector<Coeff> alpha(N);
    vector<Row> kernel(N);
    for (int i=0;i<2*N;++i) {
        if (i==N) file.read(reinterpret_cast<char*>(label.data()),4*N);
        float x[81];
        file.read(reinterpret_cast<char*>(x),sizeof(x));
        if (!file) return 2;
        for (int j=0;j<D;++j) {
            float v=x[10+9*(j/7)+j%7];
            float g=v/(v+.08f)+(v+v);
            X[i][j]=g;
            norm[i]+=g*g;
        }
    }
    if (file.peek()!=EOF) return 3;
    for (int sweep=0;sweep<3;++sweep) {
        for (int lo=0;lo<N;lo+=B) {
            int base=lo+(sweep==2?N:0);
            array<Row,D> data{};
            for (int i=0;i<B;++i)
                for (int f=0;f<D;++f) data[f][i]=X[base+i][f];
            for (int j=0;j<N;++j) {
                Row dots{};
                for (int f=0;f<D;++f)
                    for (int i=0;i<B;++i) dots[i]+=X[j][f]*data[f][i];
                for (int i=0;i<B;++i) {
                    float u=(dots[i]+dots[i])/(norm[j]+norm[base+i]+.00001f);
                    float a=u*u, b=a*a, c=a*b;
                    kernel[j][i]=c*c;
                }
            }
            array<Row,C> score{};
            for (int k=0;k<C;++k)
                for (int j=0;j<N;++j)
                    for (int i=0;i<B;++i)
                        score[k][i]+=kernel[j][i]*alpha[j][k];
            for (int i=0;i<B;++i) {
                if (sweep<2) {
                    for (int k=0;k<C;++k) {
                        float residual=(k==int(label[lo+i])?1.f:0.f)-score[k][i];
                        float &w=alpha[lo+i][k];
                        w+=.85f*(residual-.06f*w);
                        if (!isfinite(w)) return 4;
                    }
                } else {
                    array<float,C> votes;
                    for (int k=0;k<C;++k) votes[k]=score[k][i];
                    uint32_t pred=max_element(votes.begin(),votes.end())-votes.begin();
                    out.write(reinterpret_cast<const char*>(&pred),4);
                }
            }
        }
    }
    for (const auto &v:alpha) audit.write(reinterpret_cast<const char*>(v.data()),4*C);
    return !(out.flush() && audit.flush());
}

