#include "draft_choice.h"
#include "ggml.h"
#include "ggml-cuda.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstring>
namespace {
constexpr int threads=128, span=512;
struct Stats {float maxv;int id;float sum;};
__device__ inline Stats prefer(Stats a, Stats b){
    return (b.maxv>a.maxv || (b.maxv==a.maxv && b.id<a.id))?b:a;
}
__device__ inline Stats warp_best(Stats a){
    for(int off=16;off;off/=2){Stats b={__shfl_down_sync(~0u,a.maxv,off),__shfl_down_sync(~0u,a.id,off),0};a=prefer(a,b);}
    return a;
}
__device__ inline float warp_sum_choice(float x){for(int off=16;off;off/=2)x+=__shfl_down_sync(~0u,x,off);return x;}
template<bool merge> __global__ void choose(const float* dot,const float* bias,const float* base,const int* ids,
        Stats* partial,int* result,int count,float cap){
    __shared__ Stats warps[threads/32];
    __shared__ Stats best;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int first=merge?0:blockIdx.x*span;
    const int end=merge?count:min(count,first+span);
    Stats local={-CUDART_INF_F,0x7fffffff,0};
    float seen[span/threads];
    for(int j=first+threadIdx.x;j<end;j+=threads){
        Stats a;
        if constexpr(merge)a=partial[j];
        else{
            float v=__fadd_rn(__fadd_rn(dot[j],bias[j]),base[j]);
            if(cap>0.f)v=__fmul_rn(tanhf(__fmul_rn(v,1.f/cap)),cap);
            seen[(j-first)/threads]=v;a={v,j,0};
        }
        local=prefer(local,a);
    }
    local=warp_best(local);
    if(lane==0)warps[warp]=local;
    __syncthreads();
    if(warp==0){
        local=lane<threads/32?warps[lane]:Stats{-CUDART_INF_F,0x7fffffff,0};
        local=warp_best(local);if(!lane)best=local;
    }
    __syncthreads();
    float sum=0;
    for(int j=first+threadIdx.x;j<end;j+=threads){
        if constexpr(merge)sum+=partial[j].sum*expf(partial[j].maxv-best.maxv);
        else sum+=expf(seen[(j-first)/threads]-best.maxv);
    }
    sum=warp_sum_choice(sum);if(!lane)warps[warp].sum=sum;
    __syncthreads();
    if(warp==0){
        sum=warp_sum_choice(lane<threads/32?warps[lane].sum:0.f);
        if(!lane){
            if constexpr(merge){result[0]=ids?ids[best.id]:best.id;result[1]=__float_as_int(sum);}
            else partial[blockIdx.x]={best.maxv,best.id,sum};
        }
    }
}
float get_cap(const ggml_tensor* t){float v;std::memcpy(&v,&t->op_params[8],4);return v;}
void local_cuda(ggml_tensor* d,void* st,void*){
    choose<false><<<d->ne[1],threads,0,(cudaStream_t)st>>>((const float*)d->src[0]->data,
       (const float*)d->src[1]->data,(const float*)d->src[2]->data,nullptr,(Stats*)d->data,nullptr,d->src[0]->ne[0],get_cap(d));
}
void final_cuda(ggml_tensor* d,void* st,void*){
    choose<true><<<1,threads,0,(cudaStream_t)st>>>(nullptr,nullptr,nullptr,d->src[1]?(const int*)d->src[1]->data:nullptr,
                      (Stats*)d->src[0]->data,(int*)d->data,d->src[0]->ne[1],0);
}
void local_cpu(ggml_tensor* d,int ith,int nth,void*){
    const float* dot=(const float*)d->src[0]->data,*bias=(const float*)d->src[1]->data,*base=(const float*)d->src[2]->data;
    const float cap=get_cap(d);const int n=d->src[0]->ne[0];
    for(int b=ith;b<d->ne[1];b+=nth){
        Stats s={-INFINITY,0,0};float values[span];const int len=std::min(span,n-b*span);
        for(int i=0;i<len;i++){
            const int j=b*span+i;const float v=dot[j]+bias[j]+base[j];
            values[i]=cap>0?cap*std::tanh(v*(1.f/cap)):v;
            if(values[i]>s.maxv){s.id=j;s.maxv=values[i];}
        }
        for(int i=0;i<len;i++)s.sum+=std::exp(values[i]-s.maxv);
        ((Stats*)d->data)[b]=s;
    }
}
void final_cpu(ggml_tensor* d,int ith,int,void*){
    if(ith)return;const auto* data=(const Stats*)d->src[0]->data;const int n=d->src[0]->ne[1];
    int best=0;for(int i=1;i<n;i++)if(data[i].maxv>data[best].maxv)best=i;
    float sum=0;for(int i=0;i<n;i++)sum+=data[i].sum*std::exp(data[i].maxv-data[best].maxv);
    ((int*)d->data)[0]=d->src[1]?((const int*)d->src[1]->data)[data[best].id]:data[best].id;
    std::memcpy((int*)d->data+1,&sum,4);
}
ggml_cuda_custom_op a{GGML_CUDA_CUSTOM_MAGIC,local_cuda,nullptr},b{GGML_CUDA_CUSTOM_MAGIC,final_cuda,nullptr};
}
ggml_tensor* inkling_draft_choice(ggml_context* ctx,ggml_tensor* dot,ggml_tensor* bias,ggml_tensor* base,ggml_tensor* ids,float cap){
    GGML_ASSERT(ggml_is_contiguous(dot) && ggml_is_contiguous(bias) && ggml_is_contiguous(base));
    GGML_ASSERT(dot->type==GGML_TYPE_F32 && bias->type==GGML_TYPE_F32 && base->type==GGML_TYPE_F32);
    auto n=ggml_nelements(dot);
    GGML_ASSERT(ggml_nelements(bias)==n && ggml_nelements(base)==n);
    ggml_tensor* input[]={dot,bias,base};
    auto* p=ggml_custom_4d(ctx,GGML_TYPE_I32,3,(n+span-1)/span,1,1,input,3,local_cpu,GGML_N_TASKS_MAX,&a);
    std::memcpy(&p->op_params[8],&cap,4);
    ggml_tensor* src[]={p,ids};
    return ggml_custom_4d(ctx,GGML_TYPE_I32,2,1,1,1,src,ids?2:1,final_cpu,1,&b);
}
