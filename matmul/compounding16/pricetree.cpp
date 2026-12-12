// Price a single input's copy tree under nonnegative storage rents.
// A subtree serves an interval of consecutive reads. Work backwards through all
// requested times and all changes in storage price. At each event we can hold
// the current carrier, split the requests, or pay to change tiers. The retained
// plan is a proposal for a joint placement model. This is not a global bound.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace std;
namespace{
constexpr int D=16,K=32,N=D*(D+1)/2;
int id(int i,int j){return j*(j+1)/2+i;}
struct Move{int time,parent,tier;};

struct Pricing{
  int k,n,scale,look;
  const int *need,*events,*prefix;
  vector<uint8_t> rule;
  alignas(64) int value[N][K];
  Move *out;
  int *edges;
  int count=1;
  int visits=0;
  Pricing(int k,int n,int scale,int look,const int *need,const int *events,const int *prefix,
          Move *out,int *edges):k(k),n(n),scale(scale),look(look),need(need),events(events),
          prefix(prefix),rule(n*N*K),out(out),edges(edges){}
  uint8_t* choices(int t,int i,int j){return rule.data()+K*(t*N+id(i,j));}

  void follow(int i,int j,int z,int tick,int node){
    for(int u=tick;u<n;++u){
      int a=choices(u,i,j)[z];
      if(a>=32){
        int next=count++;
        if(next>=96)throw runtime_error("too many captures");
        out[next]={events[u],node,a-32};
        node=next;
        z=a-32;
        a=choices(u,i,j)[z];
        if(a>=32)throw runtime_error("cyclic transfer");
      }
      if(a>0){
        if(a<=i || a>j)throw runtime_error("split");
        follow(i,a-1,z,u,node);
        follow(a,j,z,u,node);
        return;
      }
      if(events[u]==need[i]){
        edges[i]=node;
        if(i<j)follow(i+1,j,z,u,node);
        return;
      }
    }
    throw runtime_error("lost a request");
  }

  int run(int64_t* stats){
    // value[i,j,z] includes the accumulated prefix rent of a carrier of
    // price z, so doing nothing at a non-demand event requires no update.
    int first=D;
    for(int u=n-1;u>=0;--u){
      int t=events[u];
      if(first && need[first-1]==t)--first;
      const int *price=prefix+u*K;
      for(int i=min(D,first+look)-1;i>=first;--i){
        for(int j=i;j<D;j++){
          ++visits;
          auto *action=choices(u,i,j);
          int *current=value[id(i,j)];
          if(t==need[i]){
            if(i==j)for(int z=1;z<=k;++z)current[z]=scale*z+price[z];
            else for(int z=1;z<=k;++z)current[z]=scale*z+value[id(i+1,j)][z];
          }
          // With a split, both halves start from the same existing carrier.
          // Sharing a hold edge is never more expensive than paying twice.
          for(int q=i+1;q<=j;++q){
            const int *left=value[id(i,q-1)],*right=value[id(q,j)];
            for(int z=1;z<=k;++z){
              int alt=left[z]+right[z]-price[z];
              if(alt<current[z]){
                current[z]=alt;
                action[z]=q;
              }
            }
          }
          int best=numeric_limits<int>::max(),dest=-1;
          for(int z=1;z<=k;++z){
            int cost=current[z]-price[z];
            if(cost<best){best=cost;dest=z;}
          }
          for(int z=1;z<=k;++z){
            int alt=price[z]+scale*z+best;
            if(alt<current[z]){
              current[z]=alt;
              action[z]=32+dest;
            }
          }
        }
      }
    }
    if(first)throw runtime_error("missing reads");
    int root=1;
    auto row=value[id(0,D-1)];
    for(int z=2;z<=k;++z)if(row[z]<row[root])root=z;
    out[0]={0,-1,root};
    follow(0,D-1,root,0,0);
    stats[0]=row[root];stats[1]=visits;
    return count;
  }
};
}
extern "C" int price_tree(int k,int n,int scale,int look,const int *need,const int *events,
                          const int *prefix,Move *out,int *edges,int64_t* stats){
  if(k<1||k>=K||n<D||n>25000||scale<1||scale>100000||look<1||look>D)return -1;
  try{
    Pricing p(k,n,scale,look,need,events,prefix,out,edges);
    return p.run(stats);
  }catch(...){return -1;}
}
