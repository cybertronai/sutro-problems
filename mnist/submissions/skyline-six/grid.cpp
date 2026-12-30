// A blocking, globally serial Model 3 interpreter for Skyline Six.
// All participating processors are in row 0. One access at a time eliminates
// link, FIFO, tape and scratch contention. Every source is billed individually.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
static constexpr int W=250,S=512,N=W*S;
static_assert(sizeof(float)==4 && numeric_limits<float>::is_iec559,"IEEE binary32 required");
enum Op { SET, COPY, ADD, SUB, MUL, DIV, EQ, GT, SELECT, RECV, SEND, KINDS };
const char* names[]={"set","copy","add","sub","mul","div","cmp.eq","cmp.gt","select","recv","send"};
struct Insn { int32_t op,p,d,a,b,c; };
static_assert(sizeof(Insn)==24);
static void check(bool ok,const char* msg){ if(!ok) throw runtime_error(msg); }
template<class T>
static vector<T> load(const char* file) {
    ifstream s(file,ios::binary|ios::ate);
    check(s.good(),"cannot open file");
    auto n=s.tellg();
    check(n>0 && n%sizeof(T)==0,"bad file length");
    vector<T> data(size_t(n)/sizeof(T));
    s.seekg(0);
    s.read(reinterpret_cast<char*>(data.data()),n);
    check(s.good(),"read failed");
    return data;
}
struct Cell {
    int uses=0,dist=0,u=0,v=0;
    bool written=false;
    float data=0;
};
struct Audit {
    vector<Cell> mem=vector<Cell>(N);
    array<int,KINDS> opcount{};
    array<int,W> in{},out{};
    int footprint=0,peak_tile=0;
    int64_t rd=0,wr=0,remote_r=0,remote_w=0,rx=0,tx=0;
    int64_t local_hops=0,tape_hops=0,mesh_hops=0,cycles=0;
    static int sources(int op){
        if(op==SET || op==RECV) return 0;
        if(op==SEND || op==COPY) return 1;
        return op==SELECT ? 3 : 2;
    }
    void count(int addr,bool store){
        check(0<=addr && addr<N,"invalid scratch address");
        Cell& x=mem[addr];
        check(store || x.written,"uninitialized read");
        if(store)x.written=true;
        ++x.uses;
    }
    void place(const vector<Insn>& code,const char* dump){
        for(const auto& i:code){
            check(0<=i.op && i.op<KINDS && 0<=i.p && i.p<W,"unknown instruction or tile");
            int m=sources(i.op);
            if(m>0)count(i.a,false);
            if(m>1)count(i.b,false);
            if(m>2)count(i.c,false);
            if(i.op!=SEND)count(i.d,true);
            if(i.op==RECV)check(i.d/S==i.p,"nonlocal recv");
            if(i.op==SEND)check(i.a/S==i.p,"nonlocal send");
        }
        // Legal positions (u,v) have local displacement (u-64,v-63).
        vector<tuple<int,int,int>> legal;
        for(int u=0;u<128;++u)for(int v=0;v<128;++v)
            if(u<32 || u>=96 || v<32 || v>=96)
                legal.emplace_back(abs(u-64)+abs(v-63),u,v);
        sort(legal.begin(),legal.end());
        check(legal.size()==12288 && get<0>(legal.front())==32,"bad mesh layout");
        ofstream f(dump);
        f<<"address,column,row,u,v,d,accesses\n";
        for(int p=0;p<W;++p){
            vector<pair<int,int>> by_access;
            for(int a=p*S;a<(p+1)*S;++a)
                if(mem[a].uses)by_access.emplace_back(-mem[a].uses,a);
            sort(by_access.begin(),by_access.end());
            check(by_access.size()<=legal.size(),"tile capacity exceeded");
            footprint+=int(by_access.size());
            peak_tile=max(peak_tile,int(by_access.size()));
            for(int k=0;k<int(by_access.size());++k){
                int a=by_access[k].second;
                Cell& x=mem[a];
                tie(x.dist,x.u,x.v)=legal[k];
                f<<a<<','<<p<<",0,"<<x.u<<','<<x.v<<','<<x.dist<<','<<x.uses<<'\n';
            }
        }
        check(f.good(),"cannot write mapping");
        for(auto& x:mem)x.written=false;
    }
    void access(int p,int a,bool write,bool tape){
        Cell& x=mem[a];
        check(write||x.written,"read before write in replay");
        x.written|=write;
        if(write)++wr;else ++rd;
        local_hops+=2*x.dist;
        ++cycles;
        int links=abs(p-a/S);
        if(links){
            mesh_hops+=256LL*links;
            if(write){++remote_w;cycles+=links+1;}
            else {++remote_r;cycles+=2*links;}
        }
        if(tape){
            check(links==0,"bad port alignment");
            tape_hops+=64;
            ++cycles;
        }
    }
    void run(const vector<Insn>& code,const vector<float>& input,vector<float>& output){
        check(input.size()==19000,"expected 19000 input words");
        for(const auto& i:code){
            ++opcount[i.op];
            int m=sources(i.op);
            if(m>0)access(i.p,i.a,false,i.op==SEND);
            if(m>1)access(i.p,i.b,false,false);
            if(m>2)access(i.p,i.c,false,false);
            float a=m>0?mem[i.a].data:0,b=m>1?mem[i.b].data:0,c=m>2?mem[i.c].data:0,z=0;
            switch(i.op){
                case SET:z=float(i.a);break;
                case COPY:z=a;break;
                case ADD:z=a+b;break;
                case SUB:z=a-b;break;
                case MUL:z=a*b;break;
                case DIV:check(b!=0,"zero divisor");z=a/b;break;
                case EQ:z=(a==b);break;
                case GT:z=(a>b);break;
                case SELECT:z=a?b:c;break;
                case RECV:
                    check(in[i.p]<76,"tape overrun");
                    z=input[i.p+W*in[i.p]++];++rx;break;
                case SEND:
                    check(out[i.p]<4,"too many predictions");
                    check(a>=0 && a<=9 && a==int(a),"non-digit prediction");
                    output[i.p+W*out[i.p]++]=a;++tx;continue;
                default:throw runtime_error("unimplemented operation");
            }
            check(isfinite(z),"nonfinite result");
            access(i.p,i.d,true,i.op==RECV);
            mem[i.d].data=z;
        }
        for(int p=0;p<W;++p)check(in[p]==76 && out[p]==4,"incomplete tapes");
    }
    void report(double elapsed) const {
        cout<<setprecision(14)<<"{\n  \"opcode_counts\":{";
        for(int i=0;i<KINDS;++i)
            cout<<(i?",":"")<<'"'<<names[i]<<"\":"<<opcount[i];
        cout<<"},\n  \"reads\":"<<rd<<", \"writes\":"<<wr
            <<", \"remote_reads\":"<<remote_r<<", \"remote_writes\":"<<remote_w
            <<", \"recv\":"<<rx<<", \"send\":"<<tx
            <<",\n  \"active_processors\":"<<W<<", \"peak_scratch_bytes\":"<<4LL*footprint
            <<", \"max_scratch_bytes_one_tile\":"<<4*peak_tile
            <<",\n  \"local_word_hops\":"<<local_hops<<", \"mesh_word_hops\":"<<mesh_hops
            <<", \"tape_word_hops\":"<<tape_hops
            <<",\n  \"energy_fJ\":"<<(local_hops+mesh_hops+tape_hops)
            <<", \"cycles\":"<<cycles<<", \"host_score_s\":"<<elapsed<<"\n}\n";
    }
};
int main(int argc,char** argv)try{
    check(argc==5,"usage: grid trace.bin input.f32 prediction.f32 placement.csv");
    uint32_t one=1;
    check(*reinterpret_cast<unsigned char*>(&one)==1,"little-endian host required");
    auto start=Clock::now();
    auto code=load<Insn>(argv[1]);
    auto input=load<float>(argv[2]);
    vector<float> output(1000);
    Audit a;
    a.place(code,argv[4]);
    a.run(code,input,output);
    ofstream dst(argv[3],ios::binary);
    dst.write(reinterpret_cast<const char*>(output.data()),output.size()*4);
    dst.close();
    check(dst.good(),"prediction write failed");
    a.report(chrono::duration<double>(Clock::now()-start).count());
    return 0;
}catch(const exception& e){
    cerr<<e.what()<<'\n';
    return 1;
}
