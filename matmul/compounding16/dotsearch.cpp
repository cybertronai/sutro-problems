// Time-expanded beam for the products of one scalar output. Every partial sum
// and every product will be read exactly once, including the final result.
// Charging at birth makes pending partials interchangeable within a memory tier.
#include <cstdint>
#include <algorithm>
#include <array>
#include <vector>
#include <stdexcept>
#include <random>
#include <unordered_map>
using namespace std;
namespace{
constexpr int K=32, M=8;
using Key=uint64_t;
struct Action { int step,left,right,z; };
struct Prev { int parent; Action action; };
struct State { Key key; int fee,index; };
struct Candidate { Key key; int fee; uint32_t tie; int parent; Action action; };
struct Layer {
 vector<Candidate> offers;
 unordered_map<Key,int> index;
 void clear(){offers.clear();index.clear();}
 void offer(const Candidate &p){
   auto [it,newkey]=index.emplace(p.key,offers.size());
   if(newkey)offers.push_back(p);
   else {
     auto &old=offers[it->second];
     if(p.fee<old.fee || (p.fee==old.fee && p.tie<old.tie))old=p;
   }
 }
};
struct Beam {
 int k,n,limit,maximum,breadth,choices;
 const int *time,*load;
 const int16_t *space;
 mt19937 rng;
 vector<Prev> path;
 vector<array<int,K>> hold;
 array<Layer,M+1> work;
 array<vector<State>,M+1> next;
 int64_t visits=0,moves=0,dropped=0;
 vector<int> future;
 Beam(int k,int n,int limit,int maximum,int breadth,int choices,const int* time,
       const int* load,const int16_t* space,unsigned seed):
    k(k),n(n),limit(limit),maximum(maximum),breadth(breadth),choices(choices),
    time(time),load(load),space(space),rng(seed),hold(n),future(n+1,0){}
 int at(int step,int z)const{return space[(step*2)*(k+1)+z];}
 int through(int step,int z)const{return space[(step*2+1)*(k+1)+z];}
 static int tier(Key key,int i){return (key>>(5*i))&31;}
 static Key remove(Key key,int i){
    Key bits=(Key(1)<<(5*i))-1;
    return (key&bits)|((key>>5)&~bits);
 }
 static Key insert(Key key,int n,int z){
    int i=0;
    while(i<n && tier(key,i)<z)++i;
    Key bits=(Key(1)<<(5*i))-1;
    return (key&bits)|((key&~bits)<<5)|(Key(z)<<(5*i));
 }
 bool valid(int step,Key key,int m)const{
   int prev=0,count=0;
   for(int i=0;i<m;++i){
     int z=tier(key,i);
     count=(prev==z?count+1:1);
     if(count>through(step,z))return false;
     prev=z;
   }
   return true;
 }

 void write(int step,int m,Key key,int fee,int parent,int left,int right){
   // The number of additions remaining is m plus the number of future
   // products. The final output goes into a slot that lasts until exit.
   int cap=limit-fee-future[step+1]-m;
   int tried=0,safe=0,proven=-1;
   int pos=0;
   for(int z=1;z<=min(k,cap);++z){
     int occ=0;
     while(pos<m && tier(key,pos)==z){++pos;++occ;}
     if(occ>=at(step,z))continue;
     int deadline=occ>=through(step,z)?step:hold[step][z];
     if(m==0 && deadline==step)continue;
     if(tried>=choices && safe>=choices && deadline<=proven)continue;
     if(deadline>step)++safe;
     ++tried;
     proven=max(proven,deadline);
     Key child=insert(key,m,z);
     work[m+1].offer({child,fee+z,uint32_t(rng()),parent,{step,left,right,z}});
     ++moves;
     if(tried>=choices && safe>=choices && proven==n)break;
   }
 }
 void expand(int step,int m,const Candidate& s,int link){
   ++visits;
   if(m>=2){
     for(int i=0;i<m;++i){
       int a=tier(s.key,i);
       if(i && tier(s.key,i-1)==a)continue;
       for(int j=i+1;j<m;++j){
         int b=tier(s.key,j);
         if(j>i+1 && tier(s.key,j-1)==b)continue;
         write(step,m-2,remove(remove(s.key,j),i),s.fee,link,a,b);
       }
     }
   }
   if((step+1<n || m==1) && valid(step,s.key,m))next[m].push_back({s.key,s.fee,link});
 }
 int run(Action* results){
   if(k<1||k>=K||n<16||maximum<2||maximum>M||choices<1||breadth<1||!load[0])
      throw runtime_error("shape");
   int count=0;
   for(int t=n-1;t>=0;--t){
     int cheap=k+1;
     for(int z=1;z<=k;++z){
       if(at(t,z))cheap=min(z,cheap);
       hold[t][z]=through(t,z)==0?t:(t+1==n?n:hold[t+1][z]);
     }
     if(load[t])++count;
     future[t]=future[t+1]+(load[t]?cheap+1:0);
   }
   if(count!=16)throw runtime_error("products");
   next[0].push_back({0,0,-1});
   for(int t=0;t<n;++t){
     for(auto& q:work)q.clear();
     for(int m=0;m<=maximum;++m){
       for(const auto& s:next[m]){
         if(load[t]){
           if(m<maximum)write(t,m,s.key,s.fee,s.index,0,0);
         }else{
           work[m].offer({s.key,s.fee,uint32_t(rng()),s.index,{t,0,0,0}});
         }
       }
       next[m].clear();
     }
     for(int m=maximum;m>=1;--m){
       auto& pool=work[m].offers;
       if(pool.empty())continue;
       // Keep the best persistent states as well as very cheap short-lived
       // states that can be consumed before crossing the next gap.
       auto cmp=[](const Candidate& a,const Candidate& b){
         return a.fee<b.fee || (a.fee==b.fee && a.tie<b.tie);
       };
       int width=0,immediate=0;
       sort(pool.begin(),pool.end(),cmp);
       for(const auto& c:pool){
         bool survives=valid(t,c.key,m);
         if(survives && ++width>breadth){++dropped;continue;}
         if(!survives && ++immediate>breadth){++dropped;continue;}
         int idx=c.parent;
         if(c.action.z){
           idx=path.size();
           path.push_back({c.parent,c.action});
         }
         expand(t,m,c,idx);
       }
     }
   }
   if(next[1].empty())return 0;
   auto chosen=next[1].front();
   int length=31;
   for(int i=chosen.index;i>=0;i=path[i].parent){
     if(!length)throw runtime_error("too many operations");
     results[--length]=path[i].action;
   }
   if(length)throw runtime_error("missing operations");
   return chosen.fee;
 }
};
}
extern "C" int dot_search(int k,int n,int limit,int maximum,int breadth,int choices,const int* time,
    const int* load,const int16_t* space,unsigned seed,Action *results,int64_t* stats){
  if(n<16||n>50000)return -1;
  try{
   Beam be(k,n,limit,maximum,breadth,choices,time,load,space,seed);
   int score=be.run(results);
   stats[0]=be.visits;stats[1]=be.moves;stats[2]=be.dropped;
   return score;
  }catch(...){return -1;}
}
