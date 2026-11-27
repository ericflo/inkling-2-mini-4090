#include "draft_vocab.h"

namespace {
__global__ void gather_rows(unsigned char* dest, const unsigned char* source, const int32_t* ids,
                            int row_bytes) {
    const int row = blockIdx.x;
    dest += size_t(row) * row_bytes;
    source += size_t(ids[row]) * row_bytes;
    for (int col = threadIdx.x; col < row_bytes; col += blockDim.x) dest[col] = source[col];
}
}

cudaError_t copy_draft_vocabulary(void* dest, const void* source, const int32_t* ids,
                                  int rows, size_t row_bytes, cudaStream_t stream) {
    gather_rows<<<rows, 128, 0, stream>>>(static_cast<unsigned char*>(dest),
        static_cast<const unsigned char*>(source), ids, static_cast<int>(row_bytes));
    return cudaGetLastError();
}

#include "ggml.h"
#include "ggml-cuda.h"
#include <cuda_bf16.h>
#include <cmath>

namespace {
constexpr int draft_columns = 8;
constexpr int row_threads = 128;
__global__ void selected_projection(const __nv_bfloat162* weights, const float2* hidden,
        const int32_t* ids, float* logits, int width_pairs, int selected, int tokens) {
    const int row = blockIdx.x;
    const auto* w = weights + size_t(ids[row]) * width_pairs;
    float values[draft_columns] = {};
    for (int p = threadIdx.x; p < width_pairs; p += row_threads) {
        const float2 a = __bfloat1622float2(w[p]);
#pragma unroll
        for (int t = 0; t < draft_columns; ++t) {
            if (t >= tokens) break;
            const float2 x = hidden[t*width_pairs+p];
            values[t] = fmaf(a.x,x.x,values[t]);
            values[t] = fmaf(a.y,x.y,values[t]);
        }
    }
    __shared__ float partial[draft_columns][row_threads/32];
#pragma unroll
    for (int t = 0; t < draft_columns; ++t) {
        if (t >= tokens) break;
        float v = values[t];
        for (int d=16; d; d/=2) v += __shfl_xor_sync(0xffffffff,v,d);
        if (threadIdx.x%32==0) partial[t][threadIdx.x/32] = v;
    }
    __syncthreads();
    if (threadIdx.x<32) {
#pragma unroll
        for (int t = 0; t < draft_columns; ++t) {
            if (t >= tokens) break;
            float v = threadIdx.x<row_threads/32 ? partial[t][threadIdx.x] : 0.f;
            for (int d=16; d; d/=2) v += __shfl_xor_sync(0xffffffff,v,d);
            if (!threadIdx.x) logits[t*selected+row] = v;
        }
    }
}

void projection_cuda(ggml_tensor* dst,void* stream,void*) {
    const auto *w=dst->src[0], *h=dst->src[1], *v=dst->src[2];
    selected_projection<<<dst->ne[0],row_threads,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat162*>(w->data),static_cast<const float2*>(h->data),
        static_cast<const int32_t*>(v->data),static_cast<float*>(dst->data),w->ne[0]/2,dst->ne[0],h->ne[1]);
}
void projection_cpu(ggml_tensor* dst,int ith,int nth,void*) {
    const auto *w=dst->src[0], *h=dst->src[1], *v=dst->src[2];
    const auto* input=static_cast<const float*>(h->data);
    const auto* ids=static_cast<const int32_t*>(v->data);
    const auto* weight=static_cast<const ggml_bf16_t*>(w->data);
    for (int row=ith; row<dst->ne[0]; row+=nth) for (int t=0;t<dst->ne[1];++t) {
        float sum=0;
        for (int i=0;i<w->ne[0];++i)
            sum=std::fma(ggml_bf16_to_fp32(weight[size_t(ids[row])*w->ne[0]+i]), input[t*w->ne[0]+i],sum);
        static_cast<float*>(dst->data)[t*dst->ne[0]+row]=sum;
    }
}
ggml_cuda_custom_op projection_op{GGML_CUDA_CUSTOM_MAGIC,projection_cuda,nullptr};
}

ggml_tensor* project_draft_rows(ggml_context* ctx,ggml_tensor* weight,ggml_tensor* hidden,ggml_tensor* ids) {
    GGML_ASSERT(weight->type==GGML_TYPE_BF16 && hidden->type==GGML_TYPE_F32 && ids->type==GGML_TYPE_I32);
    GGML_ASSERT(hidden->ne[0]==weight->ne[0] && weight->ne[0]%2==0 && hidden->ne[1]<=draft_columns);
    GGML_ASSERT(ggml_is_contiguous(weight) && ggml_is_contiguous(hidden) && ggml_is_contiguous(ids));
    ggml_tensor* inputs[]={weight,hidden,ids};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,ggml_nelements(ids),hidden->ne[1],1,1,inputs,3,
                           projection_cpu,GGML_N_TASKS_MAX,&projection_op);
}
