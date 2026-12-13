// CPU execution of the serialized grid program. Scratch addresses start at zero here.
#include <bit>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using Word=std::uint32_t;
using Count=std::uint64_t;
struct Instruction { Word base[5]; std::int32_t slope[5]; };
struct Block { Word count; std::vector<Instruction> code; };
static_assert(sizeof(Instruction)==40 && sizeof(Word)==4);
static_assert(std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native==std::endian::little);

Word read_word(std::istream &in) {
    Word value;
    in.read(reinterpret_cast<char*>(&value),sizeof(value));
    if(!in)throw std::runtime_error("short input");
    return value;
}
float real(Word u){return std::bit_cast<float>(u);}
Word bits(float f){
    if(!std::isfinite(f))throw std::runtime_error("non-finite arithmetic");
    return std::bit_cast<Word>(f);
}

template<bool trace>
void run(const std::vector<Block>& blocks,Word words,const char* tape,const char* pred,const char* address_log){
    std::ifstream input(tape,std::ios::binary);
    std::ofstream output(pred,std::ios::binary);
    std::vector<Word> mem(words,0x7fc00000);
    std::vector<Count> visits(trace?4*words:0);
    Count received=0,sent=0;
    for(const auto& block:blocks)for(Word k=0;k<block.count;k++)for(const auto& op:block.code){
        auto arg=[&](int j){return op.base[j]+k*op.slope[j];};
        Word id=arg(0),dst=arg(1),a=arg(2),b=arg(3),c=arg(4);
        if constexpr(trace) {
            if(id==1)visits.at(2*words+dst)++;
            else if(id==2)visits.at(3*words+a)++;
            else {
                visits.at(words+dst)++;
                if(id>=3)visits.at(a)++;
                if(id>=4)visits.at(b)++;
                if(id==10)visits.at(c)++;
            }
        }
        switch(id) {
            case 0:mem[dst]=a;break;
            case 1:mem[dst]=read_word(input);received++;break;
            case 2:output.write(reinterpret_cast<char*>(&mem[a]),4);sent++;break;
            case 3:mem[dst]=mem[a];break;
            case 4:mem[dst]=bits(real(mem[a])+real(mem[b]));break;
            case 5:mem[dst]=bits(real(mem[a])-real(mem[b]));break;
            case 6:mem[dst]=bits(real(mem[a])*real(mem[b]));break;
            case 7:mem[dst]=bits(real(mem[a])/real(mem[b]));break;
            case 8:mem[dst]=real(mem[a])<real(mem[b]);break;
            case 9:mem[dst]=real(mem[a])==real(mem[b]);break;
            case 10:mem[dst]=mem[a]?mem[b]:mem[c];break;
            default:throw std::runtime_error("unknown operation");
        }
    }
    if(input.peek()!=EOF || !output)throw std::runtime_error("tape length or output");
    if constexpr(trace) {
        std::ofstream log(address_log,std::ios::binary);
        log.write(reinterpret_cast<char*>(visits.data()),8*visits.size());
        if(!log)throw std::runtime_error("trace write");
    }
    std::cout<<received<<" in, "<<sent<<" out\n";
}

int main(int argc,char** argv){
    if(argc!=4 && argc!=5)return 1;
    std::ifstream f(argv[1],std::ios::binary);
    Word words=read_word(f),n=read_word(f);
    std::vector<Block> blocks(n);
    for(auto& block:blocks){
        block.count=read_word(f);
        block.code.resize(read_word(f));
        f.read(reinterpret_cast<char*>(block.code.data()),40*block.code.size());
        if(!f)return 2;
    }
    if(f.peek()!=EOF)return 3;
    if(argc==5)run<true>(blocks,words,argv[2],argv[3],argv[4]);
    else run<false>(blocks,words,argv[2],argv[3],nullptr);
}
