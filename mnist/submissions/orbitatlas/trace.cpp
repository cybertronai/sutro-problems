// A chronological v4 trace, with a scalar IEEE binary32 interpreter and an independent wire bill.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Time=chrono::steady_clock;
using i64=int64_t;
enum {SET,COPY,ADD,SUB,MUL,DIV,GT,EQ,SELECT,RECV,SEND,KINDS};
struct Op{int op,p,d,a,b,c;};
struct Rate{int p,addr,den;};
struct Example{int index,mode;};
struct Header{int magic,n,t,epochs,batch,warps,center,store,port,raw,pred,gradients,cores;};
struct Cell{ i64 owner,u,v,uses; };
static_assert(sizeof(Header)==52 && sizeof(Op)==24 && sizeof(Cell)==32);
static_assert(sizeof(float)==4 && numeric_limits<float>::is_iec559);
void check(bool ok,const char* err){if(!ok)throw runtime_error(err);}
template<class T>void readv(ifstream& f,vector<T>&x,size_t n){
    x.resize(n);f.read((char*)x.data(),n*sizeof(T));check(f.good(),"truncated input");
}
template<class T>T one(ifstream& f){
    T t;f.read((char*)&t,sizeof(t));check(f.good(),"expected object");return t;
}
struct Plan{
    Header h;
    vector<int> tile,grad,lr;
    vector<Rate> slots;
    vector<Example> order;
    vector<vector<Op>> block;
    explicit Plan(const char* file){
        ifstream f(file,ios::binary);
        h=one<Header>(f);
        check(h.magic==0x4f524701 && h.n>0 && h.t>0 && h.n%h.batch==0 && h.port==h.store+h.n*197,"invalid plan");
        readv(f,tile,h.port+250);
        readv(f,grad,h.gradients);
        readv(f,slots,h.cores);
        readv(f,lr,h.n*h.epochs/h.batch);
        readv(f,order,h.n*h.epochs);
        block.resize(7+h.warps);
        for(auto& b:block)readv(f,b,one<int>(f));
        check(f.peek()==EOF,"unexpected extra plan bytes");
        for(int e=0;e<h.epochs;e++){
            vector<bool> seen(h.n);
            for(int i=0;i<h.n;i++){
                auto [k,m]=order[e*h.n+i];
                check(k>=0 && k<h.n && !seen[k] && m>=0 && m<=h.warps,"bad schedule");
                seen[k]=true;
            }
        }
    }
    template<class V>void execute(V& v)const{
        int k=0,step=0;
        auto receive=[&](int d){
            int p=k++%250;
            v.op({RECV,p,h.port+p});
            v.op({COPY,p,d,h.port+p});
        };
        v.fragment(0); // Initial weights, constants and optimizer state.
        auto image=[&](){
            for(int j=0;j<784;j++)receive(h.raw+197+j);
            v.fragment(6+h.warps);
        };
        for(int i=0;i<h.n;i++){
            image();
            for(int j=0;j<196;j++)v.op({COPY,h.center,h.store+197*i+j,h.raw+j});
        }
        for(int i=0;i<h.n;i++)receive(h.store+197*i+196);
        for(int offset=0;offset<int(order.size());offset+=h.batch){
            for(int b=0;b<h.batch;b++){
                auto [i,m]=order[offset+b];
                for(int j=0;j<197;j++)v.op({COPY,h.center,h.raw+j,h.store+i*197+j});
                v.fragment(5+m);v.fragment(1);v.fragment(2);
            }
            for(auto [p,addr,den]:slots){
                v.op({SET,p,addr,lr[step]});
                v.op({DIV,p,addr,addr,den});
            }
            v.fragment(3);step++;
        }
        for(int i=0;i<h.t;i++){
            image();
            v.fragment(5);v.fragment(1);v.fragment(4);
            int p=i%250;
            v.op({COPY,h.center,h.port+p,h.pred});
            v.op({SEND,p,0,h.port+p});
        }
        check(k==h.n*785+h.t*784 && step==int(lr.size()),"incomplete schedule");
    }
};
struct VM{
    const Plan& q;
    vector<float> mem,tape,labels;
    size_t next=0;
    explicit VM(const Plan& q,const char* file):q(q),mem(q.tile.size(),numeric_limits<float>::quiet_NaN()){
        ifstream f(file,ios::binary);
        readv(f,tape,785*q.h.n+784*q.h.t);
        check(f.peek()==EOF,"unexpected tape suffix");
    }
    void op(Op x){
        auto [k,p,d,a,b,c]=x;
        float*M=mem.data();
        switch(k){
         case SET:M[d]=float(a);break;
         case COPY:M[d]=M[a];break;
         case ADD:M[d]=M[a]+M[b];break;
         case SUB:M[d]=M[a]-M[b];break;
         case MUL:M[d]=M[a]*M[b];break;
         case DIV:M[d]=M[a]/M[b];break;
         case GT:M[d]=M[a]>M[b];break;
         case EQ:M[d]=M[a]==M[b];break;
         case SELECT:M[d]=M[a]!=0?M[b]:M[c];break;
         case RECV:check(p==int(next%250),"bad receive port");M[d]=tape.at(next++);break;
         case SEND:check(p==int(labels.size()%250),"bad send port");labels.push_back(M[a]);return;
         default:throw runtime_error("unknown instruction");
        }
        check(isfinite(M[d]),"nonfinite arithmetic");
    }
    void fragment(int k){for(auto x:q.block[k])op(x);}
    void save(const char* file){
        check(next==tape.size() && int(labels.size())==q.h.t,"tape length");
        ofstream f(file,ios::binary);
        for(auto v:labels)check(v>=0 && v<=9 && v==int(v),"digit required");
        f.write((char*)labels.data(),labels.size()*sizeof(float));
        check(f.good(),"prediction output failed");
    }
};
#include "rows.hpp"
struct Bill{
    const Plan& q;
    vector<Cell> cell;
    vector<i64> uses;
    vector<bool> issued,touched,done;
    vector<i64> count,calls;
    array<i64,KINDS> by{};
    i64 reads=0,writes=0,rr=0,rw=0,local=0,mesh=0,tape=0,cycles=0,rx=0,tx=0;
    explicit Bill(const Plan& q,const char* layout):q(q),uses(q.tile.size()),issued(31250),touched(31250),done(q.block.size()),count(q.block.size()),calls(q.block.size()){
        ifstream f(layout,ios::binary);
        readv(f,cell,q.tile.size());
        check(f.peek()==EOF,"unexpected layout suffix");
        vector<size_t> coords;
        for(size_t i=0;i<cell.size();i++){
            auto [p,u,v,n]=cell[i];
            check(q.tile[i]==p && p>=0 && p<31250 && u>=0 && u<128 && v>=0 && v<128,"invalid placement");
            check(u<=31 || u>=96 || v<=31 || v>=96,"reserved CPU address");
            touched[p]=true;
            coords.push_back(16384*p+128*u+v);
        }
        sort(coords.begin(),coords.end());
        check(adjacent_find(coords.begin(),coords.end())==coords.end(),"duplicate coordinates");
        count[0]=1;count[6+q.h.warps]=q.h.n+q.h.t;
        for(auto x:q.order){++count[5+x.mode];++count[1];++count[2];}
        count[3]=q.lr.size();
        count[4]=q.h.t;count[5]+=q.h.t;count[1]+=q.h.t;
    }
    void access(int p,int addr,bool store,i64 mult){
        auto [o,u,v,n]=cell.at(addr);
        check(store || uses[addr]>0,"read before write");
        uses[addr]+=mult;
        i64 L=abs(p%250-o%250)+abs(p/250-o/250);
        i64 x=-16000+128*(o%250),y=128*(o/250);
        i64 d=abs((x+u)-(x+64))+abs((y+1+v)-(y+64));
        local+=max<i64>(50,2*d)*mult;
        mesh+=256*L*mult;
        if(store){
            writes+=mult;
            if(L)rw+=mult;
            cycles+=(L?L+2:1)*mult;
        }else{
            reads+=mult;
            if(L)rr+=mult;
            cycles+=(1+2*L)*mult;
        }
    }
    void op(Op x,i64 mult=1){
        auto [k,p,d,a,b,c]=x;
        check(k>=0 && k<KINDS && p>=0 && p<31250,"opcode or issuer");
        issued[p]=true;
        by[k]+=mult;
        if(k==RECV || k==SEND){
            int addr=k==RECV?d:a;
            check(cell.at(addr).owner==p && mult==1,"tape operand or multiplicity");
            auto& pos=k==RECV?rx:tx;
            check((pos++)%250==p%250,"incorrect port order");
            tape+=128*(p/250)+64;
            cycles+=1+p/250; // local access accounts for one more cycle
        }
        if(k!=SET && k!=RECV)access(p,a,false,mult);
        if(k>=ADD && k<=SELECT)access(p,b,false,mult);
        if(k==SELECT)access(p,c,false,mult);
        if(k!=SEND)access(p,d,true,mult);
    }
    void fragment(int k){
        // Addresses repeat literally. Visit at first use, when initialized cells form the smallest set.
        ++calls[k];
        if(done[k])return;
        done[k]=true;
        for(auto x:q.block[k])op(x,count[k]);
    }
    void finish(){
        check(rx==q.h.n*785+q.h.t*784 && tx==q.h.t,"incorrect tape totals");
        i64 ins=0;
        for(auto x:by)ins+=x;
        for(size_t i=0;i<cell.size();i++)check(uses[i]==cell[i].uses,"independent per-cell count mismatch");
        for(size_t i=0;i<count.size();i++)check(calls[i]==count[i],"fragment count mismatch");
        cout<<"{\"instructions\":"<<ins<<",\"by_op\":[";
        for(int k=0;k<KINDS;k++)cout<<(k?",":"")<<by[k];
        cout<<"],\"active_issuers\":"<<std::count(issued.begin(),issued.end(),true)
            <<",\"tiles_with_scratch\":"<<std::count(touched.begin(),touched.end(),true)
            <<",\"reads\":"<<reads<<",\"writes\":"<<writes<<",\"remote_reads\":"<<rr<<",\"remote_writes\":"<<rw
            <<",\"local_hops\":"<<local<<",\"mesh_hops\":"<<mesh<<",\"tape_hops\":"<<tape
            <<",\"total_fJ\":"<<local+tape+mesh<<",\"cycles\":"<<cycles<<"}\n";
    }
};
int main(int argc,char** argv){
    try{
        check(argc==4 || argc==5,"usage: trace bill PROGRAM LAYOUT | trace run PROGRAM TAPE PRED");
        Plan q(argv[2]);
        string mode=argv[1];
        if(mode=="bill" && argc==4){
            Bill bill(q,argv[3]);q.execute(bill);bill.finish();
        }else if(mode=="run" && argc==5){
            VM v(q,argv[3]);q.execute(v);v.save(argv[4]);
        }else if((mode=="rows" || mode=="compare") && argc==5){
            VM v(q,argv[3]); Rows<50> b(v);b.run();
            if(mode=="compare"){
                VM base(q,argv[3]);q.execute(base);
                check(base.labels==v.labels && base.next==v.next,"prediction mismatch");
                check(!memcmp(v.mem.data(),base.mem.data(),base.mem.size()*4),"memory bit mismatch");
                cout<<"exact float words "<<base.mem.size()<<", predictions "<<base.labels.size()<<"\n";
            }
            v.save(argv[4]);
        }else throw runtime_error("bad arguments");
    }catch(exception& e){cerr<<e.what()<<'\n';return 1;}
}
