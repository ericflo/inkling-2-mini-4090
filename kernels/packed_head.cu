#include "packed_head.h"
#include "packed_encoding.cuh"
#include "ggml.h"
#include "ggml-cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr int width=2304, group_size=64, threads=128;
using inkling_head::Encoding;
using inkling_head::Exceptions;
using inkling_head::decode_pair;

template<class T> void upload(T*& device,const std::vector<T>& host){
    auto err=cudaMalloc(&device,std::max<size_t>(1,host.size()*sizeof(T)));
    if(err==cudaSuccess && !host.empty()) err=cudaMemcpy(device,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice);
    if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
}

__global__ void expand(Encoding w,ushort2* out,int first,int rows){
    const size_t n=(size_t)rows*(width/2);
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        out[i]=decode_pair(w,first+i/(width/2),2*(i%(width/2)));
}

// Each lane fetches eight consecutive weights. Several vocabulary rows share one CTA.
template<int WarpsPerRow, int Tokens>
__global__ void multiply_vector(Encoding w, const float4* hidden, float* out, int rows, int tokens) {
    constexpr int row_threads = 32 * WarpsPerRow;
    constexpr int rows_per_block = 256 / row_threads;
    const int local_row = threadIdx.x / row_threads;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * rows_per_block + local_row;
    const int token0 = blockIdx.y * Tokens;
    float sums[Tokens] = {};
    if (row < rows) {
        for (int col = (threadIdx.x % row_threads) * 8; col < width; col += row_threads * 8) {
            const size_t start = size_t(row) * width + col;
            const uint2 bytes = *reinterpret_cast<const uint2*>(w.mantissa + start);
            const unsigned exp = *reinterpret_cast<const unsigned*>(w.exponents + start / 2);
            const bool escaped = (exp & (exp >> 1) & (exp >> 2) & (exp >> 3) & 0x11111111u) != 0;
            uint2 actual = {};
            if (escaped) {
                const Exceptions meta = w.exceptions[row];
                const int group = col / group_size;
                const size_t where = (meta.offset + __popcll(meta.groups & ((1ull << group) - 1))) * group_size;
                actual = *reinterpret_cast<const uint2*>(w.overflow + where + col % group_size);
            }
            float weights[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int shift = (k % 4) * 8;
                const unsigned byte = ((k < 4 ? bytes.x : bytes.y) >> shift) & 255;
                const unsigned e = escaped ? (((k < 4 ? actual.x : actual.y) >> shift) & 255)
                                           : 109u + ((exp >> (4 * k)) & 15u);
                weights[k] = __uint_as_float(((byte & 128) << 24) | (e << 23) | ((byte & 127) << 16));
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) if (token0 + t < tokens) {
                const auto* x = hidden + (size_t(token0 + t) * width + col) / 4;
                const float4 a = x[0], b = x[1];
                const float values[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) sums[t] = fmaf(weights[k],values[k],sums[t]);
            }
        }
    }
    __shared__ float partial[rows_per_block][Tokens][WarpsPerRow];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float sum = sums[t];
        for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffffu,sum,d);
        if (lane == 0) {
            if constexpr (WarpsPerRow == 1) {
                if (row < rows && token0+t < tokens) out[size_t(token0+t)*rows+row] = sum;
            } else partial[local_row][t][(threadIdx.x % row_threads) / 32] = sum;
        }
    }
    if constexpr (WarpsPerRow > 1) {
        __syncthreads();
        if (threadIdx.x % row_threads < Tokens && row < rows) {
            const int t = threadIdx.x % row_threads;
            float sum = partial[local_row][t][0];
            for (int w = 1; w < WarpsPerRow; ++w) sum += partial[local_row][t][w];
            if (token0+t < tokens) out[size_t(token0+t)*rows+row] = sum;
        }
    }
}

template<int Warps> void launch_vector(Encoding weights, const float2* x, float* out, int rows, int t, cudaStream_t stream) {
    const int blocks = (rows + 8 / Warps - 1) / (8 / Warps);
    auto* input = reinterpret_cast<const float4*>(x);
    if (t == 1) multiply_vector<Warps,1><<<blocks,256,0,stream>>>(weights,input,out,rows,t);
    else if (t <= 4) multiply_vector<Warps,4><<<blocks,256,0,stream>>>(weights,input,out,rows,t);
    else multiply_vector<Warps,8><<<dim3(blocks,(t+7)/8),256,0,stream>>>(weights,input,out,rows,t);
}

template<int lanes, int block_threads=threads> __global__ void multiply(Encoding w,const float2* hidden,float* out,int rows,int tokens){
    const int row=blockIdx.x,t0=blockIdx.y*lanes;
    float sum[lanes]={};
    for(int j=threadIdx.x;j<width/2;j+=block_threads){
        const auto weights=decode_pair(w,row,2*j);
        const float a=__uint_as_float(uint32_t(weights.x)<<16),b=__uint_as_float(uint32_t(weights.y)<<16);
#pragma unroll
        for(int t=0;t<lanes;++t)if(t0+t<tokens){
            const auto x=hidden[(size_t)(t0+t)*(width/2)+j];
            sum[t]=fmaf(a,x.x,sum[t]);sum[t]=fmaf(b,x.y,sum[t]);
        }
    }
    __shared__ float partial[lanes][block_threads/32];
#pragma unroll
    for(int t=0;t<lanes;++t){
        float x=sum[t];
        for(int delta=16;delta;delta/=2)x+=__shfl_xor_sync(0xffffffff,x,delta);
        if(threadIdx.x%32==0)partial[t][threadIdx.x/32]=x;
    }
    __syncthreads();
    if(threadIdx.x<32){
#pragma unroll
        for(int t=0;t<lanes;++t)if(t0+t<tokens){
            float x=threadIdx.x<block_threads/32?partial[t][threadIdx.x]:0.f;
            for(int delta=16;delta;delta/=2)x+=__shfl_xor_sync(0xffffffff,x,delta);
            if(threadIdx.x==0)out[(size_t)(t0+t)*rows+row]=x;
        }
    }
}
}

struct PackedHead {
    Encoding encoded;
    const ggml_bf16_t* original=nullptr;
    int rows=0,mode=0;
    ggml_cuda_custom_op project_op{},expand_op{},mma_op{};
    ~PackedHead(){
        cudaFree(encoded.mantissa);cudaFree(encoded.exponents);cudaFree(encoded.overflow);cudaFree(encoded.exceptions);
        cudaFree(encoded.planes);cudaFree(encoded.groups);
    }
};

inkling_head::WeightView inkling_head::view_weights(const PackedHead* h) {
    return {h->encoded,reinterpret_cast<const uint16_t*>(h->original),h->rows};
}

namespace {
void run_projection(ggml_tensor* dst,void* stream,void* userdata){
    const auto& h=*static_cast<PackedHead*>(userdata);
    auto* x=static_cast<const float2*>(dst->src[0]->data);
    auto* out=static_cast<float*>(dst->data);
    const int t=dst->ne[1];
    const auto st=static_cast<cudaStream_t>(stream);
    static const int warps = [] {
        const char* setting = std::getenv("INKLING_HEAD_WARPS");
        return setting ? std::atoi(setting) : 0;
    }();
    if (!h.encoded.planes && warps == 1) return launch_vector<1>(h.encoded,x,out,h.rows,t,st);
    if (!h.encoded.planes && warps == 2) return launch_vector<2>(h.encoded,x,out,h.rows,t,st);
    if (!h.encoded.planes && warps == 4) return launch_vector<4>(h.encoded,x,out,h.rows,t,st);
    if(t==1)multiply<1><<<h.rows,threads,0,st>>>(h.encoded,x,out,h.rows,t);
    else if(t<=4)multiply<4><<<h.rows,threads,0,st>>>(h.encoded,x,out,h.rows,t);
    else multiply<8><<<dim3(h.rows,(t+7)/8),threads,0,st>>>(h.encoded,x,out,h.rows,t);
}
void run_mma(ggml_tensor* dst,void* stream,void* userdata){
    auto& h=*static_cast<PackedHead*>(userdata);
    // ggml MMVF selects 256 threads for 1,152 BF16 pairs on Ada. This preserves
    // each lane's FMA sequence and both levels of its XOR reduction.
    if (dst->ne[1] == 1) {
        multiply<1,256><<<h.rows,256,0,static_cast<cudaStream_t>(stream)>>>(
            h.encoded,static_cast<const float2*>(dst->src[0]->data),static_cast<float*>(dst->data),h.rows,1);
        return;
    }
    inkling_head::multiply_packed_mma(h.encoded,static_cast<const float*>(dst->src[0]->data),
                                    static_cast<float*>(dst->data),h.rows,dst->ne[1],static_cast<cudaStream_t>(stream));
}
void run_expansion(ggml_tensor* dst,void* stream,void* userdata){
    const auto& h=*static_cast<PackedHead*>(userdata);
    expand<<<std::min<int64_t>(65535,(ggml_nelements(dst)/2+255)/256),256,0,static_cast<cudaStream_t>(stream)>>>
        (h.encoded,static_cast<ushort2*>(dst->data),dst->op_params[8],dst->ne[1]);
}
void cpu_projection(ggml_tensor* dst,int ith,int nth,void* userdata){
    auto& head=*static_cast<PackedHead*>(static_cast<ggml_cuda_custom_op*>(userdata)->userdata);
    auto* x=static_cast<const float*>(dst->src[0]->data);
    auto* out=static_cast<float*>(dst->data);
    for(int row=ith;row<head.rows;row+=nth)for(int t=0;t<dst->ne[1];++t){
        float sum=0;
        for(int i=0;i<width;++i)sum=std::fma(ggml_bf16_to_fp32(head.original[(size_t)row*width+i]),x[t*width+i],sum);
        out[(size_t)t*head.rows+row]=sum;
    }
}
void cpu_expansion(ggml_tensor* dst,int ith,int nth,void* userdata){
    auto& head=*static_cast<PackedHead*>(static_cast<ggml_cuda_custom_op*>(userdata)->userdata);
    for(int row=ith;row<dst->ne[1];row+=nth)
        std::memcpy(static_cast<uint8_t*>(dst->data)+row*dst->nb[1],
                    head.original+(size_t)(dst->op_params[8]+row)*width,width*sizeof(ggml_bf16_t));
}
}

std::shared_ptr<PackedHead> pack_output_weights(ggml_tensor* tensor,int mode){
    GGML_ASSERT(tensor->type==GGML_TYPE_BF16 && tensor->ne[0]==width && ggml_is_contiguous(tensor));
    auto head=std::make_shared<PackedHead>();
    head->rows=tensor->ne[1];head->mode=mode;head->original=static_cast<const ggml_bf16_t*>(tensor->data);
    head->project_op={GGML_CUDA_CUSTOM_MAGIC,run_projection,head.get()};
    head->mma_op={GGML_CUDA_CUSTOM_MAGIC,run_mma,head.get()};
    head->expand_op={GGML_CUDA_CUSTOM_MAGIC,run_expansion,head.get()};
    const auto* raw=static_cast<const uint16_t*>(tensor->data);
    const size_t n=ggml_nelements(tensor);
    const char* bits=std::getenv("INKLING_HEAD_EXP_BITS");
    if(bits && std::atoi(bits)==3){
        const size_t groups=n/group_size;
        std::vector<uint8_t> mantissa(n),overflow;
        std::vector<uint64_t> planes(3*groups);
        std::vector<inkling_head::ExponentGroupIndex> index((groups+3)/4);
        for(size_t g=0;g<groups;++g){
            auto& meta=index[g/4];
            if(g%4==0)meta.first=overflow.size();
            meta.offsets[g%4]=static_cast<uint8_t>(overflow.size()-meta.first);
            uint64_t a=0,b=0,c=0;
            for(unsigned j=0;j<64;++j){
                const size_t at=g*64+j;
                const uint16_t w=raw[at];
                const unsigned e=(w>>7)&255;
                mantissa[at]=((w>>8)&128)|(w&127);
                const unsigned code=e>=116 && e<=122 ? e-116 : 7;
                if(code==7)overflow.push_back(e);
                const uint64_t bit=uint64_t(1)<<j;
                if(code&1)a|=bit;
                if(code&2)b|=bit;
                if(code&4)c|=bit;
            }
            planes[g*3]=a;planes[g*3+1]=b;planes[g*3+2]=c;
        }
        auto& d=head->encoded;
        upload(d.mantissa,mantissa);upload(d.planes,planes);upload(d.groups,index);upload(d.overflow,overflow);
        const size_t bytes=mantissa.size()+planes.size()*8+index.size()*sizeof(index[0])+overflow.size();
        std::fprintf(stderr,"lossless BF16 head: %zu weights, %.2f MiB on GPU, three-bit exponents, mode %d\n",
                     n,bytes/1048576.,mode);
        return head;
    }
    std::vector<uint8_t> mantissa(n),exponents(n/2),overflow;
    std::vector<Exceptions> exceptions(head->rows);
    for(int row=0;row<head->rows;++row){
        auto& meta=exceptions[row];meta.offset=overflow.size()/group_size;
        for(int g=0;g<width/group_size;++g){
            const size_t start=(size_t)row*width+g*group_size;
            bool rare=false;
            for(int j=0;j<group_size;j+=2){
                int pair=0;
                for(int k=0;k<2;++k){
                    const uint16_t w=raw[start+j+k];
                    const int e=(w>>7)&255;
                    rare|=e<109||e>123;
                    pair|=((e<109||e>123)?15:e-109)<<(4*k);
                    mantissa[start+j+k]=((w>>8)&128)|(w&127);
                }
                exponents[(start+j)/2]=pair;
            }
            if(rare){meta.groups|=1ull<<g;for(int j=0;j<group_size;++j)overflow.push_back((raw[start+j]>>7)&255);}
        }
    }
    auto& d=head->encoded;
    upload(d.mantissa,mantissa);upload(d.exponents,exponents);upload(d.overflow,overflow);upload(d.exceptions,exceptions);
    std::fprintf(stderr,"lossless BF16 head: %zu weights, %.2f MiB on GPU, mode %d\n",n,
        (mantissa.size()+exponents.size()+overflow.size()+exceptions.size()*sizeof(Exceptions))/1048576.,mode);
    return head;
}

ggml_tensor* packed_weight_rows(ggml_context* ctx,PackedHead* head,ggml_tensor* dep,int first,int count){
    GGML_ASSERT(first>=0 && count>0 && first+count<=head->rows);
    auto* dst=ggml_custom_4d(ctx,GGML_TYPE_BF16,width,count,1,1,&dep,1,cpu_expansion,GGML_N_TASKS_MAX,&head->expand_op);
    dst->op_params[8]=first;
    return dst;
}

ggml_tensor* packed_output(ggml_context* ctx,PackedHead* head,ggml_tensor* hidden,bool target){
    GGML_ASSERT(hidden->type==GGML_TYPE_F32 && hidden->ne[0]==width);
    if(!ggml_is_contiguous(hidden))hidden=ggml_cont(ctx,hidden);
    static const bool fused_mma=[]{
        const char* setting=std::getenv("INKLING_PACKED_MMA");
        return setting && std::atoi(setting)>0;
    }();
    static const bool fused_single=[] {
        const char* setting=std::getenv("INKLING_PACKED_SINGLE_MMVF");
        return setting && std::atoi(setting)>0;
    }();
    const bool use_fused = (fused_single && hidden->ne[1]==1) ||
                           (fused_mma && hidden->ne[1]>=2 && hidden->ne[1]<=8);
    if(head->mode==2 && target && use_fused && head->rows%32==0)
        return ggml_custom_4d(ctx,GGML_TYPE_F32,head->rows,hidden->ne[1],1,1,&hidden,1,
                              cpu_projection,GGML_N_TASKS_MAX,&head->mma_op);
    if(head->mode==2 && target){
        // The normal ggml BF16 multiply consumes the original bits, one vocabulary stripe at a time.
        constexpr int stripe=8192;
        auto* out=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,head->rows,hidden->ne[1]);
        for(int first=0;first<head->rows;first+=stripe){
            auto* w=packed_weight_rows(ctx,head,hidden,first,std::min(stripe,head->rows-first));
            auto* scores=ggml_mul_mat(ctx,w,hidden);
            ggml_prec_set_acc(scores,GGML_PREC_F32);
            out=ggml_set_2d_inplace(ctx,out,scores,out->nb[1],(size_t)first*sizeof(float));
        }
        return out;
    }
    return ggml_custom_4d(ctx,GGML_TYPE_F32,head->rows,hidden->ne[1],1,1,&hidden,1,
                          cpu_projection,GGML_N_TASKS_MAX,&head->project_op);
}
