#pragma once
#include <cuda_runtime.h>
#include <cstdint>
struct PackedHead;
namespace inkling_head {
struct Exceptions { uint64_t groups; uint32_t offset; };
struct ExponentGroupIndex {
    uint32_t first;
    uint8_t offsets[4];
};
struct Encoding {
    uint8_t *mantissa=nullptr, *exponents=nullptr, *overflow=nullptr;
    Exceptions* exceptions=nullptr;
    uint64_t* planes=nullptr;
    ExponentGroupIndex* groups=nullptr;
};

__device__ inline ushort2 decode_pair(const Encoding& w,int row,int col){
    constexpr int width=2304, group_size=64;
    const size_t offset=(size_t)row*width+col;
    const uint16_t m=*reinterpret_cast<const uint16_t*>(w.mantissa+offset);
    if(w.planes) {
        const size_t group=offset/64;
        const int pos=col%64;
        const auto* p=w.planes+3*group;
        const uint64_t a=p[0],b=p[1],c=p[2];
        const unsigned ea=((a>>pos)&1u)|(((b>>pos)&1u)<<1)|(((c>>pos)&1u)<<2);
        const unsigned eb=((a>>(pos+1))&1u)|(((b>>(pos+1))&1u)<<1)|(((c>>(pos+1))&1u)<<2);
        unsigned first=116+ea,second=116+eb;
        if(ea==7 || eb==7) {
            const auto chunk=w.groups[group/4];
            const size_t which=chunk.first+chunk.offsets[group%4]+__popcll((a&b&c)&((uint64_t(1)<<pos)-1));
            if(ea==7)first=w.overflow[which];
            if(eb==7)second=w.overflow[which+unsigned(ea==7)];
        }
        return make_ushort2(((m&128)<<8)|(first<<7)|(m&127),(m&0x8000)|(second<<7)|((m>>8)&127));
    }
    const int nibble=w.exponents[offset/2];
    int a=nibble&15,b=nibble>>4;
    if(a==15||b==15){
        const Exceptions e=w.exceptions[row];
        const int g=col/group_size;
        const size_t where=(e.offset+__popcll(e.groups&((1ull<<g)-1)))*group_size+col%group_size;
        const auto raw=*reinterpret_cast<const uchar2*>(w.overflow+where);
        a=raw.x;b=raw.y;
    }else{a+=109;b+=109;}
    return make_ushort2(((m&128)<<8)|(a<<7)|(m&127),(m&0x8000)|(b<<7)|((m>>8)&127));
}

struct WeightView {Encoding weights; const uint16_t* original; int rows;};
WeightView view_weights(const PackedHead* head);
void multiply_packed_mma(Encoding weights,const float* hidden,float* output,int rows,int tokens,cudaStream_t stream);
}
