#include "verify_argmax.h"
#include <math_constants.h>
namespace {
constexpr int stripes=128, nt=128;
struct Best {float value;int id;};
__device__ inline Best choose(Best a,Best b){
    return b.value>a.value || (b.value==a.value && b.id<a.id) ? b : a;
}
__device__ inline Best warp_reduce(Best a){
    for(int off=16;off;off/=2){
        const float value=__shfl_down_sync(0xffffffff,a.value,off);
        const int id=__shfl_down_sync(0xffffffff,a.id,off);
        a=choose(a,{value,id});
    }
    return a;
}
template<bool finish> __global__ void reduce(const float* logits,Best* part,int* out,int vocab){
    const int row=blockIdx.y;
    Best best={-CUDART_INF_F,vocab};
    if constexpr(finish)best=part[row*stripes+threadIdx.x];
    else{
        const float* scores=logits+size_t(row)*vocab;
        for(int i=blockIdx.x*nt+threadIdx.x;i<vocab;i+=stripes*nt){
            const float value=scores[i];
            if(value>best.value)best={value,i};
        }
    }
    best=warp_reduce(best);
    __shared__ Best warps[nt/32];
    if(threadIdx.x%32==0)warps[threadIdx.x/32]=best;
    __syncthreads();
    if(threadIdx.x<32){
        best=threadIdx.x<nt/32?warps[threadIdx.x]:Best{-CUDART_INF_F,vocab};
        best=warp_reduce(best);
        if(!threadIdx.x){
            if constexpr(finish)out[row]=(best.id==vocab)?0:best.id;
            else part[row*stripes+blockIdx.x]=best;
        }
    }
}
}
size_t verify_argmax_bytes(int rows){return size_t(rows)*stripes*sizeof(Best);}
void verify_argmax(const float* logits,int rows,int vocabulary,int* result,void* scratch,cudaStream_t stream){
    auto* partial=static_cast<Best*>(scratch);
    reduce<false><<<dim3(stripes,rows),nt,0,stream>>>(logits,partial,result,vocabulary);
    reduce<true><<<dim3(1,rows),nt,0,stream>>>(logits,partial,result,vocabulary);
}
