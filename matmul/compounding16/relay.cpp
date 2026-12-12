// Time-expanded search for copies of a single input in unoccupied storage.
// A state lists the tiers retaining this input at one event, with increasing
// expiration times. Only one replica per price is needed in this relaxation.
// The search is restricted to moves at requests and the expiration of the
// current cheapest replica. It makes no claim of global optimality.
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <map>
#include <stdexcept>
#include <vector>

using Mask = uint32_t;
using namespace std;
constexpr int K = 31, D = 16;
int low(Mask m){return __builtin_ctz(m);}
int size_of(Mask m){return __builtin_popcount(m);}
Mask bit(int k){return Mask(1)<<k;}

struct Step {
 int prev, event;
 Mask sources, added;
 int used;
};
struct Label {
 Mask state, cover;
 int cost, copies, step;
};
struct Result {
 int time, source, tier;
};
// Exact availability of each price until the first blocked gap. During a
// group search the base time line is shared. Only releases and additional
// reservations differ. Each overlay has a short list of intervals.
struct Release { int tier, start, stop; };
struct Forbidden { int t, tier; };
void fill_ends(int n,int k,const int16_t *room,int *ends) {
 for(int z=1;z<=k;++z)ends[n*(k+1)+z]=n;
 for(int t=n-1;t>=0;--t){
   for(int z=1;z<=k;++z){
     int i=t*(k+1)+z;
     ends[i]=room[i]>0?ends[i+k+1]:t;
   }
 }
}

struct Search {
 int m,k,horizon,max_live,max_add,pref,best,goal=-1,best_copies=999;
 const int *demands;
 const int* baseline=nullptr;
 array<vector<pair<int,int>>,K> release;
 array<vector<int>,K> blocked;
 map<int,vector<Label>> layers;
 int end_at(int t,int z)const {
   int d=baseline[t*(k+1)+z];
   for(const auto &[a,b]:release[z]){
     if(a>d)break;
     if(b>d)d=baseline[b*(k+1)+z];
   }
   for(int x:blocked[z])if(x>=t && x<d)d=x;
   return min(d,horizon);
 }
 vector<Step> path;
 mt19937 rng;
 int64_t visits=0,probes=0,max_width=0;
 Search(int m,int k,const int* demands,int limit,int live,int add,int pref,unsigned seed):
     m(m),k(k),horizon(demands[m-1]+1),max_live(live),max_add(add),pref(pref),
     best(limit),demands(demands),rng(seed) {}

 // Among carriers still available, remove a carrier with a cheaper (or
 // equal cost), longer-lived substitute. A remaining one may be dropped
 // for free when its last read is established during reconstruction.
 Mask frontier(int t,Mask mask)const{
   int end=t;
   Mask active=0;
   for(; mask;mask&=mask-1){
     int z=low(mask);
     if(end_at(t,z)>end){
       active|=bit(z);
       end=end_at(t,z);
     }
   }
   return active;
 }
 Mask dominates(int t,Mask s)const{
   Mask result=0;
   int end=t;
   for(int z=1;z<=k;++z){
     if(s&bit(z))end=end_at(t,z);
     if(end_at(t,z)<=end)result|=bit(z);
   }
   return result;
 }
 bool better(int a,int ca,int b,int cb){
   if(a!=b)return a<b;
   if(pref && ca!=cb)return pref*ca<pref*cb;
   return (rng()&7)==0;
 }
 void submit(const Step& action,int cost,int copies,int i){
   ++probes;
   if(cost>best)return;
   if(i==m){
     if(goal<0 || better(cost,copies,best,best_copies)){
       goal=path.size();
       best=cost;best_copies=copies;
       path.push_back(action);
     }
     return;
   }
   int t=action.event+1;
   Mask s=frontier(t,action.sources|action.added);
   if(!s || size_of(s)>max_live)return;
   int z=low(s);
   if(cost+z+m-i-1>best)return;
   int e=min(demands[i],end_at(t,z)-1);
   if(e<demands[i] && cost+z+m-i>best)return;
   vector<Label>& q=layers[e];
   for(const auto& l:q){
     if(!(s&~l.cover) && !better(cost,copies,l.cost,l.copies))return;
   }
   Mask cover=dominates(e,s);
   q.erase(remove_if(q.begin(),q.end(),[&](const Label& l){
       return (l.state&~cover)==0 && (s==l.state || cost<l.cost || (cost==l.cost && copies*pref<=l.copies*pref));
   }),q.end());
   int j=action.prev;
   if(action.used || action.added){
     j=path.size();
     path.push_back(action);
   }
   q.push_back({s,cover,cost,copies,j});
 }
 void branch(const Label& l,int g,int consumed,bool reading,Mask rest,Mask added,int count,int cost,int cheapest){
   int paid=cost+(reading?cheapest:0);
   if(paid>best)return;
   submit({l.step,g,l.state,added,reading?cheapest:0},paid,l.copies+count,consumed);
   if(count>=max_add || consumed==m || cost+cheapest+(reading?1:0)+m-consumed>best)return;
   // If the original carrier survives and we are not serving a demand,
   // it would be enough to reconsider a new carrier at its next event.
   for(;rest;rest&=rest-1){
     int d=low(rest);
     branch(l,g,consumed,reading,rest&(rest-1),added|bit(d),count+1,cost+cheapest,min(d,cheapest));
   }
 }
 int run(const int* base,int gaps,int nr,const Release* freed,int nb,const Forbidden* forbid,Result *output,int* edges){
   if(k<1 || k>=K || m<1 || m>D || horizon>100000 || horizon<1)throw runtime_error("shape");
   auto all=bit(k+1)-2;
   baseline=base;
   if(gaps<horizon)throw runtime_error("short table");
   for(int i=0;i<nr;++i){
     auto r=freed[i];
     if(r.tier<1||r.tier>k||r.start<0||r.stop<r.start||r.stop>gaps)throw runtime_error("release");
     release[r.tier].emplace_back(r.start,r.stop);
   }
   for(int z=1;z<=k;++z)sort(release[z].begin(),release[z].end());
   for(int i=0;i<nb;++i){
     auto r=forbid[i];
     if(r.tier<1||r.tier>k)throw runtime_error("reservation");
     blocked[r.tier].push_back(r.t);
   }
   for(Mask a=frontier(0,all);a;a&=a-1)
     submit({-1,-1,0,bit(low(a)),0},0,0,0);
   int i=0;
   // Events inserted during traversal are strictly later than this one.
   // An empty layer cannot be skipped by any path with an earlier read.
   for(auto &[t,queue]:layers){
     while(i<m && demands[i]<t)++i;
     if(i==m)throw runtime_error("event after terminal");
     bool reading=demands[i]==t;
     if(reading)++i;
     Mask free=frontier(t,all);
     max_width=max(max_width,int64_t(queue.size()));
     for(const auto& l:queue){
       ++visits;
       branch(l,t,i,reading,free&~l.cover,0,0,l.cost,low(l.state));
     }
   }
   if(goal<0)return 0;
   vector<Step> route;
   for(int j=goal;j>=0;j=path[j].prev)route.push_back(path[j]);
   reverse(route.begin(),route.end());
   int n=0,r=0,actual=0;
   array<int,K> owner;
   owner.fill(-1);
   for(const auto& step:route){
     auto active=step.sources;
     for(auto q=step.added;q;q&=q-1){
       int z=low(q);
       int from=active?owner[low(active)]:-1;
       if(n>=96 || (n && from<0))throw runtime_error("route");
       if(active)actual+=low(active);
       output[n]={step.event,from,z};
       owner[z]=n++;
       active|=bit(z);
     }
     if(step.used){
       if(owner[step.used]<0 || demands[r]!=step.event)throw runtime_error("read");
       actual+=step.used;
       edges[r++]=owner[step.used];
     }
   }
   if(actual!=best || r!=m)throw runtime_error("replay");
   return n;
 }
};

extern "C" int relay_prices(int k,int m,const int16_t* room,const int* demand,int limit,
    int live,int add,int pref,unsigned seed,Result* results,int* readers,int64_t* stats){
 try{
   if(m<1||m>D||k<1||k>=K)return -1;
   Search dp(m,k,demand,limit,live,add,pref,seed);
   if(dp.horizon<1||dp.horizon>100000)return -1;
   vector<int> ends((dp.horizon+1)*(k+1));
   fill_ends(dp.horizon,k,room,ends.data());
   int n=dp.run(ends.data(),dp.horizon,0,nullptr,0,nullptr,results,readers);
   stats[0]=dp.best;stats[1]=dp.visits;stats[2]=dp.probes;stats[3]=dp.max_width;
   return n;
 }catch(...){return -1;}
}

extern "C" int relay_ends(int k,int n,const int16_t *room,int *ends){
 if(k<1||k>=K||n<1||n>100000)return -1;
 fill_ends(n,k,room,ends);
 return 0;
}
extern "C" int relay_replan(int k,int m,const int* ends,const int* demand,int limit,
    int live,int add,int pref,unsigned seed,Result* results,int* readers,int64_t* stats,
    int n,int nr,const Release* release,int nb,const Forbidden* blocked){
 try{
   if(m<1||m>D||k<1||k>=K||n<1||n>100000)return -1;
   Search dp(m,k,demand,limit,live,add,pref,seed);
   int out=dp.run(ends,n,nr,release,nb,blocked,results,readers);
   stats[0]=dp.best;stats[1]=dp.visits;stats[2]=dp.probes;stats[3]=dp.max_width;
   return out;
 }catch(...){return -1;}
}
