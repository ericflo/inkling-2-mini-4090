#include "q8_pages.h"
#include <cstdint>

// All heads in one 32-token page fit in shared memory. Stage the complete
// page before overwriting its storage. KV size and every input byte are preserved.
namespace {
constexpr int heads=8,rows=32,words=34,bytes=136,extent=heads*rows*words;
template<bool Pack,bool Value> __global__ void reorder(char* pointer,int first) {
    const int page=first+blockIdx.x;
    auto* data=reinterpret_cast<uint32_t*>(pointer)+(size_t)page*extent;
    __shared__ uint32_t tile[extent];
    for(int i=threadIdx.x;i<extent;i+=blockDim.x)tile[i]=data[i];
    __syncthreads();
    for(int i=threadIdx.x;i<extent;i+=blockDim.x) {
        // Each thread writes one word. The original row holds four 34-byte Q8 blocks.
        if constexpr (!Value) {
            const int row=Pack?i%rows:i/(heads*words);
            const int head=Pack?i/(words*rows):(i/words)%heads;
            const int word=Pack?(i/rows)%words:i%words;
            data[i]=tile[Pack?(row*heads+head)*words+word:(head*words+word)*rows+row];
        } else {
            const int row=Pack?(i/words)%rows:i/(words*heads);
            const int head=Pack?i/(words*rows):(i/words)%heads;
            const int off=(i%words)*4;
            const uint8_t* in=reinterpret_cast<const uint8_t*>(tile)+(Pack?row*heads+head:head*rows+row)*bytes;
            uint32_t bits=0;
#pragma unroll
            for(int j=0;j<4;++j) {
                const int at=off+j;
                const int from=Pack?(at<8?(at/2)*34+at%2:((at-8)/32)*34+2+(at-8)%32)
                                   :(at%34<2?(at/34)*2+at%34:8+(at/34)*32+at%34-2);
                bits|=(uint32_t)in[from]<<(j*8);
            }
            data[i]=bits;
        }
    }
}
}
cudaError_t inkling_reorder_q8_pages(void* k,void* v,int start,int count,bool pack,cudaStream_t stream) {
    if(!count)return cudaSuccess;
    if(pack) {
        reorder<true,false><<<count,256,0,stream>>>(static_cast<char*>(k),start);
        reorder<true,true><<<count,256,0,stream>>>(static_cast<char*>(v),start);
    } else {
        reorder<false,false><<<count,256,0,stream>>>(static_cast<char*>(k),start);
        reorder<false,true><<<count,256,0,stream>>>(static_cast<char*>(v),start);
    }
    return cudaGetLastError();
}
