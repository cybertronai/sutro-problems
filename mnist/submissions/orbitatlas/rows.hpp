// Execute adjacent examples together only while their training parameters stay fixed.
// Every gradient address is written exactly once per example by a terminal addition.
// These additions retain sample order and scalar binary32 rounding.
#include <cstring>
template<int B>
struct Rows{
    using R=array<float,B>;
    VM &v;
    const Plan& q;
    vector<R> m;
    vector<int> varied,uniform,outputs;
    vector<Op> seq;
    static constexpr int ACC=KINDS;
    Rows(VM& v):v(v),q(v.q),m(q.h.store){
        check(q.h.batch==B,"batch width mismatch");
        vector<bool> input(q.h.store),need(q.h.store),gradient(q.h.store),written(q.h.store);
        for(int i=0;i<197;++i)input[q.h.raw+i]=true;
        for(size_t k=5;k<q.block.size();++k)for(Op x:q.block[k])input.at(x.d)=true;
        for(int d:q.grad)gradient.at(d)=true;
        for(int j:{1,2})for(Op x:q.block[j]){
            int arity[]={0,1,2,2,2,2,2,2,3};
            check(x.op>=0 && x.op<=SELECT,"non-arithmetic kernel");
            int ar=arity[x.op];
            bool finalsum=gradient.at(x.d);
            if(finalsum)check(x.op==ADD && x.d==x.a && !written.at(x.d),"unsupported gradient write");
            int src[]={x.a,x.b,x.c};
            for(int k=finalsum;k<ar;++k){
                int a=src[k];
                check(!gradient.at(a),"gradient read within example");
                if(!written.at(a))need.at(a)=true;
            }
            if(finalsum)x.op=ACC;
            seq.push_back(x);written.at(x.d)=true;
        }
        for(int d=0;d<q.h.store;d++){
            if(need[d])(input[d]?varied:uniform).push_back(d);
            if(written[d]&&!gradient[d])outputs.push_back(d);
            if(gradient[d])check(written[d],"missing gradient");
        }
    }
    void batch(int offset){
        for(int a:uniform)m[a].fill(v.mem[a]);
        for(int j=0;j<B;j++){
            auto [i,mode]=q.order[offset+j];
            for(int r=0;r<197;r++)v.op({COPY,q.h.center,q.h.raw+r,q.h.store+i*197+r});
            v.fragment(5+mode);
            for(int a:varied)m[a][j]=v.mem[a];
        }
        for(auto [k,p,d,a,b,c]:seq){
            R& y=m[d];
            switch(k){
             case SET:y.fill(float(a));break;
             case COPY:y=m[a];break;
             case ADD:for(int j=0;j<B;j++)y[j]=m[a][j]+m[b][j];break;
             case SUB:for(int j=0;j<B;j++)y[j]=m[a][j]-m[b][j];break;
             case MUL:for(int j=0;j<B;j++)y[j]=m[a][j]*m[b][j];break;
             case DIV:for(int j=0;j<B;j++)y[j]=m[a][j]/m[b][j];break;
             case GT:for(int j=0;j<B;j++)y[j]=m[a][j]>m[b][j];break;
             case EQ:for(int j=0;j<B;j++)y[j]=m[a][j]==m[b][j];break;
             case SELECT:for(int j=0;j<B;j++)y[j]=m[a][j]!=0?m[b][j]:m[c][j];break;
             case ACC:{
                float t=v.mem[d];for(int j=0;j<B;j++)t+=m[b][j];
                check(isfinite(t),"nonfinite gradient");v.mem[d]=t;continue;
             }
             default:throw runtime_error("invalid vector operation");
            }
            if(k!=SET && k!=COPY){
                int good=1;for(int j=0;j<B;j++)good&=isfinite(y[j]);
                check(good,"nonfinite vector operation");
            }
        }
        for(int d:outputs)v.mem[d]=m[d].back();
    }
    void run(){
        auto &h=q.h;
        int k=0,step=0;
        auto receive=[&](int d){
            int p=k++%250;
            v.op({RECV,p,h.port+p});
            v.op({COPY,p,d,h.port+p});
        };
        v.fragment(0);
        auto image=[&](){
            for(int j=0;j<784;j++)receive(h.raw+197+j);
            v.fragment(6+h.warps);
        };
        for(int i=0;i<h.n;i++){
            image();
            for(int j=0;j<196;j++)v.op({COPY,h.center,h.store+197*i+j,h.raw+j});
        }
        for(int i=0;i<h.n;i++)receive(h.store+197*i+196);
        for(int offset=0;offset<int(q.order.size());offset+=B){
            batch(offset);
            for(auto [p,addr,den]:q.slots){
                v.op({SET,p,addr,q.lr[step]});
                v.op({DIV,p,addr,addr,den});
            }
            v.fragment(3); step++;
            if(h.n>=10000 && (offset+B)%h.n==0)
                cerr<<"Host replay completed training epoch "<<(offset+B)/h.n<<"/"<<h.epochs<<endl;
        }
        for(int i=0;i<h.t;i++){
            image();
            v.fragment(5);v.fragment(1);v.fragment(4);
            int p=i%250;
            v.op({COPY,h.center,h.port+p,h.pred});
            v.op({SEND,p,0,h.port+p});
        }
        check(k==h.n*785+h.t*784 && step==int(q.lr.size()),"incomplete vector schedule");
    }
};
