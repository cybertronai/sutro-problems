// Fast price estimates for new instruction sequences. No floating-point
// estimate from this tool is an archive score or an optimality certificate.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include <numeric>
#include <fstream>
#include <stdexcept>
using namespace std;

constexpr int K=28;
using Row=array<double,K>;
using Count=array<int,K>;
struct Life {int a,b,w;};

int main(int argc, char **argv){
 if (argc!=5)throw runtime_error("estimate iterations first_step input output");
 int iterations=stoi(argv[1]);
 double rate=stod(argv[2]);
 ifstream in(argv[3]);
 int n,t;
 if(!(in>>n>>t) || n<1 || t<1)throw runtime_error("invalid input");
 vector<Life> x(n);
 for(auto &e:x) if(!(in>>e.a>>e.b>>e.w) || e.a<0 || e.b<=e.a || e.b>t || e.w<=0)throw runtime_error("invalid lifetime");
 vector<Row> price(t),avg(t),best(t),slow(t),vel(t),ps(t+1);
 vector<Count> occ(t+1);
 vector<int> birth(n);
 iota(birth.begin(),birth.end(),0);
 stable_sort(birth.begin(),birth.end(),[&](int i,int j){return x[i].a<x[j].a;});
 // For a fractional, continuously migrating program, tier k has marginal
 // opportunity cost equal to the density at ranks k^2, (k+1)^2, ...
 vector<double> density(n);
 for(int i=0;i<n;++i)density[i]=double(x[i].w)/(x[i].b-x[i].a);
 vector<int> active;
 int pos=0;
 for(int u=0;u<t;++u){
  active.erase(remove_if(active.begin(),active.end(),[&](int i){return x[i].b<=u;}),active.end());
  while(pos<n && x[birth[pos]].a==u){
   int v=birth[pos++];
   active.insert(lower_bound(active.begin(),active.end(),v,[&](int a,int b){return density[a]>density[b];}),v);
  }
  double s=0;
  for(int k=K-1;k>=0;--k){
   int rank=(k+1)*(k+1);
   if(rank<(int)active.size())s+=density[active[rank]];
   price[u][k]=s;
  }
 }
 double valbest=-1e30;
 int avgstart=iterations/2;
 for(int it=0;it<=iterations;++it){
  double value=0;
  if(it==iterations){
   for(int a=0;a<t;++a)
    for(int k=0;k<K;++k)price[a][k]=avg[a][k]/(iterations-avgstart);
  }
  for(int a=0;a<t;++a)for(int k=0;k<K;++k) ps[a+1][k]=ps[a][k]+price[a][k];
  for(int k=0;k<K;++k)value-=ps[t][k]*(2*k+1);
  fill(occ.begin(),occ.end(),Count{});
  for(auto [a,b,w]:x){
   double low=1e24;
   int arg=0;
   for(int k=0;k<K;++k){
    double p=w*(k+1)+ps[b][k]-ps[a][k];
    if(p<low){low=p;arg=k;}
   }
   value+=low;
   ++occ[a][arg];--occ[b][arg];
  }
  if(value>valbest){valbest=value;best=price;}
  if(it%100==0 || it==iterations)cerr<<it<<" "<<value<<" "<<valbest<<"\n";
  if(it==iterations)break;
  if(it>=avgstart)for(int a=0;a<t;++a)for(int k=0;k<K;++k)avg[a][k]+=price[a][k];
  Count used{};
  double fraction=double(iterations-it)/iterations;
  double scale=rate*(.005+fraction*fraction);
  for(int a=0;a<t;++a)for(int k=0;k<K;++k){
   used[k]+=occ[a][k];
   double &p=price[a][k],&m=vel[a][k],&r=slow[a][k];
   double g=used[k]-(2*k+1);
   if(p<=0 && g<0)g=0;
   m=.76*m+.24*g;
   r=.90*r+.10*g*g;
   p=max(0.,p+scale*(1+max(0,7-k)*max(0,7-k))*m/(sqrt(r)+.2));
  }
 }
 ofstream dest(argv[4],ios::binary);
 dest.write(reinterpret_cast<const char*>(best.data()),t*sizeof(Row));
 if(!dest)throw runtime_error("write error");
}
