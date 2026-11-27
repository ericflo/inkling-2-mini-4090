#include "far_attention.h"
#include "sage_far.h"
#include "cache_value.cuh"
#include "flash_fwd_launch_template.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>

namespace inkling_far {
constexpr int dim = 128;
constexpr float log2e = 1.4426950408889634f;
struct Scratch {
    __half *q, *k, *v, *o;
    float *lse, *near_lse;
    size_t bytes;
};
int packed_length(int rows) { return ((rows * 3 + 127) / 128) * 128; }
int query_splits(int rows) {
    if (!std::getenv("INKLING_SAGE"))
        return 1;
    static const int bulk = [] {
        const char *setting = std::getenv("INKLING_SAGE_SPLITS");
        return setting ? std::clamp(std::atoi(setting), 1, 8) : 1;
    }();
    if (!std::getenv("INKLING_TOOL_ATTN"))
        return bulk;
    static const int warm_split = [] {
        const char* value = std::getenv("INKLING_TOOL_SPLITS");
        return value ? std::clamp(std::atoi(value), 0, 8) : 0;
    }();
    if (warm_split && rows <= 1536) return warm_split;
    if (rows <= 128)
        return 8;
    if (rows <= 384)
        return 4;
    return rows <= 768 ? std::max(bulk, 2) : bulk;
}
Scratch layout(void *memory, int rows, int heads, int kv_heads, int stripe) {
    const size_t q_elems = size_t(packed_length(rows)) * kv_heads * dim;
    const int splits = query_splits(rows);
    const size_t kv_elems = size_t(stripe) * kv_heads * dim;
    // All dimensions and the stripe are multiples of eight.
    char *base = static_cast<char *>(memory);
    size_t off = 0;
    auto take = [&](size_t size) {
        size_t start = off;
        off += (size + 255) & ~size_t(255);
        return base ? base + start : nullptr;
    };
    Scratch s;
    const bool int8 = std::getenv("INKLING_SAGE") != nullptr;
    const size_t qscale = size_t(packed_length(rows) / 32) * kv_heads * splits * sizeof(float);
    const size_t kscale = size_t(stripe / 64) * kv_heads * sizeof(float);
    s.q = reinterpret_cast<__half *>(take(int8 ? q_elems + qscale : q_elems * 2));
    s.k = reinterpret_cast<__half *>(take(int8 ? kv_elems + kscale : kv_elems * 2));
    s.v = reinterpret_cast<__half *>(take(int8 ? kv_elems : kv_elems * 2));
    s.o = reinterpret_cast<__half *>(take(q_elems * 2 * splits));
    s.lse = reinterpret_cast<float *>(take(q_elems / dim * 4 * splits));
    s.near_lse = reinterpret_cast<float *>(take(q_elems / dim * 4));
    s.bytes = off;
    return s;
}
__global__ void pack_query(const float2 *in, __half2 *out, int rows, int heads) {
    const int kv_heads = heads / 3;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads * (dim / 2))
        return;
    int h = (i / (dim / 2)) % heads, row = i / (dim / 2 * heads);
    int target = ((row * 3 + h % 3) * kv_heads + h / 3) * (dim / 2) + i % (dim / 2);
    const float2 q = in[i];
    out[target] = __floats2half2_rn(q.x, q.y);
}
__global__ void unpack_cache(const char *k, const char *v, __half2 *ko, __half2 *vo, int blocks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks * 8)
        return;
    const int b = i / 8, lane = i % 8;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
        const char *p = (side ? v : k) + size_t(b) * 18;
        const float d = __half2float(*reinterpret_cast<const __half *>(p));
        const unsigned packed = reinterpret_cast<const unsigned short *>(p + 2)[lane];
        __half2 *dst = (side ? vo : ko) + b * 16 + lane;
        dst[0] = __floats2half2_rn(d * (int(packed & 15) - 8), d * (int((packed >> 8) & 15) - 8));
        dst[8] = __floats2half2_rn(d * (int((packed >> 4) & 15) - 8), d * (int((packed >> 12) & 15) - 8));
    }
}
__global__ void unpack_other_cache(const char *k, const char *v, __half *ko, __half *vo, int count, int kt,
                                   int vt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    int row = i / dim, col = i % dim;
    ko[i] = __float2half_rn(inkling_cache_value(k + size_t(row) * inkling_cache_bytes(kt), col, kt));
    vo[i] = __float2half_rn(inkling_cache_value(v + size_t(row) * inkling_cache_bytes(vt), col, vt));
}
__global__ void merge_far(float *y, float *near_lse, const __half *far_y, const float *far_lse, int qr, int heads,
                          int splits, float lse_scale) {
    int row = blockIdx.x / heads, h = blockIdx.x % heads, col = threadIdx.x;
    int packed = row * 3 + h % 3, kh = h / 3, nh = heads / 3;
    __shared__ float weights[9];
    if (!col) {
        const float old = near_lse[blockIdx.x];
        float maxval = old;
        for (int j = 0; j < splits; j++) {
            weights[j + 1] = far_lse[(j * nh + kh) * qr + packed] * lse_scale;
            maxval = fmaxf(maxval, weights[j + 1]);
        }
        float sum = weights[0] = exp2f(old - maxval);
        for (int j = 1; j <= splits; j++) {
            weights[j] = exp2f(weights[j] - maxval);
            sum += weights[j];
        }
        for (int j = 0; j <= splits; j++)
            weights[j] /= sum;
        near_lse[blockIdx.x] = maxval + log2f(sum);
    }
    __syncthreads();
    int i = blockIdx.x * dim + col;
    float value = weights[0] * y[i];
    for (int j = 0; j < splits; j++)
        value = fmaf(weights[j + 1], __half2float(far_y[((j * qr + packed) * nh + kh) * dim + col]), value);
    y[i] = value;
}
template <int M, int N>
void launch_far_tile(const Scratch &s, int rows, int heads, int kv_heads, int keys, float scale,
                     cudaStream_t stream) {
    using namespace FLASH_NAMESPACE;
    using Traits = Flash_fwd_kernel_traits<dim, M, N, 4, false, false, cutlass::half_t>;
    Flash_fwd_params p{};
    int qr = packed_length(rows);
    p.q_ptr = s.q;
    p.k_ptr = s.k;
    p.v_ptr = s.v;
    p.o_ptr = s.o;
    p.softmax_lse_ptr = s.lse;
    p.b = 1;
    p.h = p.h_k = kv_heads;
    p.h_h_k_ratio = 1;
    p.seqlen_q = qr;
    p.seqlen_k = keys;
    p.d = p.d_rounded = dim;
    p.seqlen_q_rounded = (qr + 127) / 128 * 128;
    p.seqlen_k_rounded = (keys + 127) / 128 * 128;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = dim;
    p.q_row_stride = p.k_row_stride = p.v_row_stride = p.o_row_stride = kv_heads * dim;
    p.q_batch_stride = p.o_batch_stride = qr * p.q_row_stride;
    p.k_batch_stride = p.v_batch_stride = keys * p.k_row_stride;
    p.p_dropout = p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 255;
    p.scale_softmax = p.scale_softmax_rp_dropout = scale;
    p.scale_softmax_log2 = scale * log2e;
    p.window_size_left = p.window_size_right = -1;
    p.num_splits = 1;
    p.is_seqlens_k_cumulative = true;
    auto kernel = flash_fwd_kernel<Traits, false, false, false, false, true, true, false, false>;
    static const cudaError_t attr =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Traits::kSmemSize);
    if (attr != cudaSuccess) {
        std::fprintf(stderr, "FA shared memory: %s\n", cudaGetErrorString(attr));
        std::abort();
    }
    kernel<<<dim3(qr / M, 1, kv_heads), Traits::kNThreads, Traits::kSmemSize, stream>>>(p);
}
} // namespace inkling_far
using namespace inkling_far;
namespace {
void* far_storage = nullptr;
size_t far_capacity = 0;
struct StripePipeline {
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, ready[2] = {}, consumed[2] = {};
    char* scratch = nullptr;
    size_t capacity = 0;
};
StripePipeline pipeline;
size_t packed_key_bytes(int stripe,int kv_heads) {
    const size_t bytes = size_t(stripe)*kv_heads*dim + size_t(stripe/64)*kv_heads*sizeof(float);
    return (bytes+255) & ~size_t(255);
}
void* prepare_pipeline(int stripe, int kv_heads, cudaStream_t stream) {
    static const bool want = []{
        const char* setting=std::getenv("INKLING_STRIPE_PIPELINE");
        return setting && std::atoi(setting)>0 && std::getenv("INKLING_SAGE");
    }();
    if (!want) return nullptr;
    const size_t bytes=packed_key_bytes(stripe,kv_heads)+size_t(stripe)*kv_heads*dim;
    if (bytes<=pipeline.capacity) return pipeline.scratch;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(stream,&capture)!=cudaSuccess || capture!=cudaStreamCaptureStatusNone) return nullptr;
    if (!pipeline.stream && cudaStreamCreateWithFlags(&pipeline.stream,cudaStreamNonBlocking)!=cudaSuccess) return nullptr;
    for (auto* event : {&pipeline.start,&pipeline.ready[0],&pipeline.ready[1],&pipeline.consumed[0],&pipeline.consumed[1]})
        if (!*event && cudaEventCreateWithFlags(event,cudaEventDisableTiming)!=cudaSuccess) return nullptr;
    if (pipeline.scratch) cudaFree(pipeline.scratch);
    pipeline.scratch=nullptr; pipeline.capacity=0;
    if (cudaMalloc(&pipeline.scratch,bytes)!=cudaSuccess) {cudaGetLastError();return nullptr;}
    pipeline.capacity=bytes;
    return pipeline.scratch;
}
}
size_t release_far_attention() {
    const size_t freed = far_capacity + pipeline.capacity;
    if (pipeline.scratch) cudaFree(pipeline.scratch);
    pipeline.scratch=nullptr; pipeline.capacity=0;
    if (far_storage) cudaFree(far_storage);
    far_storage = nullptr;
    far_capacity = 0;
    return freed;
}
bool prepare_far_attention(int rows, int heads, int kv_heads, FarWorkspace *work, cudaStream_t stream) {
    static const int bulk_stripe = [] {
        const char *x = std::getenv("INKLING_FA_STRIPE");
        return x ? std::clamp(std::atoi(x) / 128, 1, 512) * 128 : 8192;
    }();
    static const int warm_stripe = [] {
        const char* value = std::getenv("INKLING_TOOL_STRIPE");
        return value ? std::clamp(std::atoi(value) / 128, 1, 512) * 128 : 0;
    }();
    const int stripe = warm_stripe && rows <= 1536 ? warm_stripe : bulk_stripe;
    if ((rows % 128 && !std::getenv("INKLING_TOOL_ATTN")) || heads != 3 * kv_heads)
        return false;
    // This server owns one CUDA device and executes one request at a time. Retain
    // the largest workspace, as ggml also does for the operation graph.
    void*& mem = far_storage;
    size_t& capacity = far_capacity;
    size_t required = layout(nullptr, rows, heads, kv_heads, stripe).bytes;
    if (required > capacity) {
        cudaStreamCaptureStatus status;
        if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone)
            return false;
        if (mem) {
            cudaFree(mem);
            mem = nullptr;
            capacity = 0;
        }
        if (cudaMalloc(&mem, required) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        capacity = required;
    }
    work->storage = mem;
    work->stripe = stripe;
    work->spare = prepare_pipeline(stripe,kv_heads,stream);
    work->near_lse = layout(mem, rows, heads, kv_heads, stripe).near_lse;
    return true;
}
void add_far_attention(const FarWorkspace &work, const float *q, const char *k, const char *v, int rows, int heads,
                       int kv_heads, int far_keys, int kt, int vt, float scale, float *out, cudaStream_t stream) {
    Scratch s = layout(work.storage, rows, heads, kv_heads, work.stripe);
    int pairs = rows * heads * dim / 2;
    static const bool sage = std::getenv("INKLING_SAGE") != nullptr;
    const int qr = packed_length(rows), max_splits = query_splits(rows);
    if (sage)
        sage_pack_query(q, rows, qr, heads, max_splits, s.q, stream);
    else {
        if (qr != rows * 3)
            cudaMemsetAsync(s.q + size_t(rows) * heads * dim, 0,
                            size_t(qr - rows * 3) * kv_heads * dim * sizeof(__half), stream);
        pack_query<<<(pairs + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const float2 *>(q),
                                                            reinterpret_cast<__half2 *>(s.q), rows, heads);
    }
    const bool overlap = sage && work.spare && far_keys > work.stripe;
    if (overlap) {
        cudaEventRecord(pipeline.start,stream);
        cudaStreamWaitEvent(pipeline.stream,pipeline.start,0);
    }
    for (int start = 0, index = 0; start < far_keys; ++index) {
        int available = std::min(work.stripe, far_keys - start);
        int splits = std::min(max_splits, available / 128);
        const int keys = (available / (128 * splits)) * 128 * splits, blocks = keys * kv_heads * (dim / 32);
        const char *kp = k + size_t(start) * kv_heads * inkling_cache_bytes(kt);
        const char *vp = v + size_t(start) * kv_heads * inkling_cache_bytes(vt);
        bool merged = false;
        if (sage) {
            const int slot=index%2;
            __half* ks=s.k;
            __half* vs=s.v;
            if (overlap) {
                if (slot) {
                    auto* scratch=static_cast<char*>(work.spare);
                    ks=reinterpret_cast<__half*>(scratch);
                    vs=reinterpret_cast<__half*>(scratch+packed_key_bytes(work.stripe,kv_heads));
                }
                if(index>=2) cudaStreamWaitEvent(pipeline.stream,pipeline.consumed[slot],0);
                sage_pack_cache(kp,vp,ks,vs,heads,keys,splits,kt,vt,pipeline.stream);
                cudaEventRecord(pipeline.ready[slot],pipeline.stream);
                cudaStreamWaitEvent(stream,pipeline.ready[slot],0);
            }
            merged = sage_far_stripe(kp, vp, s.q, ks, vs, s.o, s.lse, qr, heads, keys, splits, kt, vt, scale, stream, rows, out, s.near_lse, overlap);
            if (overlap) cudaEventRecord(pipeline.consumed[slot],stream);
        } else {
            if (kt == 2 && vt == 2)
                unpack_cache<<<(blocks * 8 + 255) / 256, 256, 0, stream>>>(
                    kp, vp, reinterpret_cast<__half2 *>(s.k), reinterpret_cast<__half2 *>(s.v), blocks);
            else
                unpack_other_cache<<<(blocks * 32 + 255) / 256, 256, 0, stream>>>(kp, vp, s.k, s.v, blocks * 32,
                                                                                  kt, vt);
            static const int tile = [] {
                const char *x = std::getenv("INKLING_FA_TILE");
                return x ? std::atoi(x) : 128;
            }();
            if (tile == 64)
                launch_far_tile<64, 64>(s, rows, heads, kv_heads, keys, scale, stream);
            else
                launch_far_tile<128, 32>(s, rows, heads, kv_heads, keys, scale, stream);
        }
        if (!merged) merge_far<<<rows * heads, dim, 0, stream>>>(out, s.near_lse, s.o, s.lse, qr, heads, splits,
                                                    sage ? 1.f : log2e);
        start += keys;
    }
}
