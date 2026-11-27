#include "draft_inputs.h"
#include <cuda_fp16.h>
#include <cstdint>

namespace {
__global__ void prepare_inputs(const char* row,const float* weights,const float* taps,float4 alpha,
        int embd,int rows,int position,int local,int global,int local_cells,int global_cells,float eps,
        float* x,float* recurrent,int* positions,int* local_indices,int* global_indices) {
    const int b=blockIdx.x,lane=threadIdx.x;
    if(b==rows+1) {
        for(int i=lane;i<rows;i+=blockDim.x)positions[i]=position+i;
        for(int i=lane;i<local;i+=blockDim.x)local_indices[i]=(position-local+i)%local_cells;
        if(global_indices)for(int i=lane;i<global;i+=blockDim.x)global_indices[i]=(position-global+i)%global_cells;
        return;
    }
    if(b>0 && b<rows) {
        for(int e=lane;e<embd;e+=blockDim.x)x[b*embd+e]=weights[embd+e];
        return;
    }
    // Both host reference reductions accumulate in double precision.
    double sum=0.;
    float* out=b==0?x:recurrent;
    for(int e=lane;e<embd;e+=blockDim.x) {
        float y;
        if(b==0) {
            const char* q=row+(e/32)*34;
            y=__half2float(*reinterpret_cast<const half*>(q))*(float)(int8_t)q[2+e%32];
        } else {
            double y0=(double)alpha.x*taps[e]+(double)alpha.y*taps[embd+e];
            y0+=(double)alpha.z*taps[embd*2+e];y0+=(double)alpha.w*taps[embd*3+e];
            y=(float)y0;
        }
        out[e]=y;sum+=(double)y*y;
    }
    __shared__ double sums[256];
    sums[lane]=sum;__syncthreads();
    for(int stride=128;stride;stride>>=1){
        if(lane<stride)sums[lane]+=sums[lane+stride];
        __syncthreads();
    }
    const float inv=(float)(1.0/sqrt(sums[0]/embd+(double)eps));
    const float* norm=weights+(b==0?0:2*embd);
    for(int e=lane;e<embd;e+=blockDim.x)out[e]=__fmul_rn(__fmul_rn(out[e],inv),norm[e]);
}
}
cudaError_t inkling_draft_inputs(const void* row,const float* weights,const float* taps,float4 alpha,
        int embd,int rows,int position,int local,int global,int local_cells,int global_cells,float eps,
        float* x,float* recurrent,int* positions,int* local_indices,int* global_indices,cudaStream_t stream) {
    prepare_inputs<<<rows+2,256,0,stream>>>(static_cast<const char*>(row),weights,taps,alpha,
        embd,rows,position,local,global,local_cells,global_cells,eps,x,recurrent,positions,local_indices,global_indices);
    return cudaGetLastError();
}
