#include "draft_choice.h"
#include "ggml.h"
#include "ggml-cuda.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
constexpr int rank=256, threads=256, block_bytes=34;
__device__ unsigned read_word(const unsigned short* p) {return unsigned(p[0])|(unsigned(p[1])<<16);}
__global__ void corrections(const unsigned char* weights,const float* latent,const float* prior,
                            const float* peak,float gap,float* result,int vocab) {
    const int lane=threadIdx.x%32, group=threadIdx.x/32;
    __shared__ __align__(8) signed char query[rank];
    __shared__ float factors[8];
    const float v=latent[threadIdx.x];
    float a=fabsf(v);
    for(int d=16;d;d/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,d));
    const float scale=a/127.f;
    query[threadIdx.x]=a?int(roundf(v/scale)):0;
    if(!lane)factors[group]=__half2float(__float2half_rn(scale));
    __syncthreads();
    const int row0=blockIdx.x*threads+group*32;
    const int row=row0+lane;
    unsigned mask=__ballot_sync(0xffffffffu,row<vocab && prior[row]>=*peak-gap);
    float answer=0;
    while(mask) {
        const int selected=__ffs(mask)-1;
        const int segment=lane/4, within=(lane%4)*8;
        const auto* block=weights+(size_t(row0+selected)*8+segment)*block_bytes;
        const auto* data=reinterpret_cast<const unsigned short*>(block+2+within);
        const auto* q=reinterpret_cast<const int*>(query+segment*32+within);
        int dot=__dp4a(int(read_word(data)),q[0],0);
        dot=__dp4a(int(read_word(data+2)),q[1],dot);
        dot+=__shfl_xor_sync(0xffffffffu,dot,1);
        dot+=__shfl_xor_sync(0xffffffffu,dot,2);
        float value=lane%4==0 ? float(dot)*(__half2float(*reinterpret_cast<const __half*>(block))*factors[segment]) : 0.f;
        for(int d=16;d;d/=2)value+=__shfl_xor_sync(0xffffffffu,value,d);
        if(lane==selected)answer=value;
        mask&=mask-1;
    }
    if(row<vocab)result[row]=answer;
}
float threshold(const ggml_tensor* t) {float v;std::memcpy(&v,&t->op_params[8],4);return v;}
void gpu(ggml_tensor* out,void* stream,void*) {
    corrections<<<(out->ne[0]+threads-1)/threads,threads,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned char*>(out->src[0]->data),static_cast<const float*>(out->src[1]->data),
        static_cast<const float*>(out->src[2]->data),static_cast<const float*>(out->src[3]->data),
        threshold(out),static_cast<float*>(out->data),out->ne[0]);
}
void cpu(ggml_tensor* out,int ith,int nth,void*) {
    const auto* latent=static_cast<const float*>(out->src[1]->data);
    const auto* prior=static_cast<const float*>(out->src[2]->data);
    const float cutoff=*static_cast<const float*>(out->src[3]->data)-threshold(out);
    signed char q[rank];float scales[8];
    for(int block=0;block<8;++block){
        float a=0;for(int j=0;j<32;++j)a=std::max(a,std::abs(latent[block*32+j]));
        float scale=a/127.f;scales[block]=ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale));
        for(int j=0;j<32;++j)q[block*32+j]=a?std::round(latent[block*32+j]/scale):0;
    }
    for(int row=ith;row<out->ne[0];row+=nth){
        float sum=0;
        if(prior[row]>=cutoff)for(int block=0;block<8;++block){
            auto* w=static_cast<const unsigned char*>(out->src[0]->data)+(size_t(row)*8+block)*block_bytes;
            ggml_fp16_t d;std::memcpy(&d,w,2);
            int dot=0;for(int j=0;j<32;++j)dot+=int(static_cast<signed char>(w[2+j]))*int(q[block*32+j]);
            sum+=float(dot)*(ggml_fp16_to_fp32(d)*scales[block]);
        }
        static_cast<float*>(out->data)[row]=sum;
    }
}
ggml_cuda_custom_op op{GGML_CUDA_CUSTOM_MAGIC,gpu,nullptr};
}
ggml_tensor* inkling_sparse_fold(ggml_context* c,ggml_tensor* weights,ggml_tensor* latent,
                                 ggml_tensor* bias,ggml_tensor* base,float gap) {
    GGML_ASSERT(weights->type==GGML_TYPE_Q8_0 && weights->ne[0]==rank && ggml_is_contiguous(weights));
    GGML_ASSERT(ggml_is_contiguous(latent) && ggml_nelements(latent)==rank);
    auto* prior=ggml_add(c,bias,base);
    auto* am=ggml_argmax(c,prior);
    auto* peak=ggml_get_rows(c,ggml_reshape_2d(c,prior,1,prior->ne[0]),am);
    ggml_tensor* input[]={weights,latent,prior,peak};
    auto* out=ggml_custom_4d(c,GGML_TYPE_F32,prior->ne[0],1,1,1,input,4,cpu,GGML_N_TASKS_MAX,&op);
    std::memcpy(&out->op_params[8],&gap,sizeof(gap));
    return out;
}
