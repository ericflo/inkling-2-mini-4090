#include "sage_far.h"
#include "cache_value.cuh"
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <type_traits>
#include "qk_int_sv_f8_cuda_sm89.cuh"

namespace {
constexpr int D = 128;
constexpr int threads = 256;
__device__ float max_abs(float val, float *shared) {
    for (int i = 16; i; i /= 2)
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, i));
    if (!(threadIdx.x % 32))
        shared[threadIdx.x / 32] = val;
    __syncthreads();
    if (threadIdx.x < 32) {
        val = threadIdx.x < threads / 32 ? shared[threadIdx.x] : 0.f;
        for (int i = 16; i; i /= 2)
            val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, i));
        if (!threadIdx.x)
            shared[0] = fmaxf(val / 127.f, 1e-12f);
    }
    __syncthreads();
    return shared[0];
}
__global__ void quant_queries(const float *x, int8_t *out, float *scales, int groups, int heads, int real_rows,
                              int splits) {
    const int first = blockIdx.x * 32, h = blockIdx.y;
    float values[32 * D / threads];
    float peak = 0.f;
    for (int i = threadIdx.x; i < 32 * D; i += threads) {
        const int row = first + i / D;
        float v = row < 3 * real_rows ? x[((row / 3) * (heads * 3) + h * 3 + row % 3) * D + i % D] : 0.f;
        values[i / threads] = v;
        peak = fmaxf(peak, fabsf(v));
    }
    __shared__ float partial[threads / 32];
    const float ds = max_abs(peak, partial);
    if (!threadIdx.x)
        for (int b = 0; b < splits; b++)
            scales[(b * heads + h) * groups + blockIdx.x] = ds;
    for (int i = threadIdx.x; i < 32 * D; i += threads)
        out[((first + i / D) * heads + h) * D + i % D] = (int8_t)__float2int_rn(values[i / threads] / ds);
}
__global__ void quant_cache(const char *k, const char *v, int8_t *ko, int8_t *vo, float *scales, int heads,
                            int keys, int kt, int vt, int per_split) {
    const int first = blockIdx.x * 64, h = blockIdx.y;
    float kvals[64 * D / threads];
    float peak = 0.f;
    __shared__ uint8_t transposed[D][65];
    __shared__ float partial[threads / 32];
    for (int i = threadIdx.x; i < 64 * D; i += threads) {
        int r = i / D, c = i % D;
        size_t off = size_t(first + r) * heads + h;
        float kval = inkling_cache_value(k + off * inkling_cache_bytes(kt), c, kt);
        kvals[i / threads] = kval;
        peak = fmaxf(peak, fabsf(kval));
        const int m = r % 16, perm = (r / 16) * 16 + (m / 8) * 2 + ((m / 2) % 4) * 4 + m % 2;
        transposed[c][perm] = __nv_cvt_float_to_fp8(inkling_cache_value(v + off * inkling_cache_bytes(vt), c, vt),
                                                    __NV_SATFINITE, __NV_E4M3);
    }
    const float ds = max_abs(peak, partial);
    if (!threadIdx.x)
        scales[((first / per_split) * heads + h) * (per_split / 64) + (first % per_split) / 64] = ds;
    for (int i = threadIdx.x; i < 64 * D; i += threads) {
        ko[((first + i / D) * heads + h) * D + i % D] = (int8_t)__float2int_rn(kvals[i / threads] / ds);
        vo[(((first / per_split) * heads + h) * D + i / 64) * per_split + first % per_split + i % 64] =
            transposed[i / 64][i % 64];
    }
}
#include "q8_sage_pack.cuh"
} // namespace
void sage_pack_query(const float *q, int rows, int qr, int heads, int splits, __half *space, cudaStream_t stream) {
    int8_t *out = reinterpret_cast<int8_t *>(space);
    auto *scales = reinterpret_cast<float *>(out + qr * (heads / 3) * D);
    quant_queries<<<dim3(qr / 32, heads / 3), threads, 0, stream>>>(q, out, scales, qr / 32, heads / 3, rows,
                                                                    splits);
}
template <int Tile, bool Buffer, ComputeUnit Unit, int WarpQ = 32, bool Merge = false, int TileK = 64, bool HalfPV = false, int ProbabilityShift = 0, bool RetryOverflow = false>
constexpr auto sage_attn = qk_int_sv_f8_attn_kernel<Tile, TileK, WarpQ, 64, D, DataType::kInt8, QuantGranularity::kPerWarp,
    QuantGranularity::kPerWarp, float, Buffer, half, Unit, MaskMode::kNone, true, false, false, HalfPV, WarpQ == 16, Merge, ProbabilityShift, RetryOverflow>;
void sage_pack_cache(const char *k, const char *v, __half *ks, __half *vs, int heads,
                     int keys, int splits, int kt, int vt, cudaStream_t stream) {
    const int h = heads / 3, span = keys / splits;
    auto *k8 = reinterpret_cast<int8_t *>(ks), *v8 = reinterpret_cast<int8_t *>(vs);
    auto *kscale = reinterpret_cast<float *>(k8 + keys * h * D);
    static const bool pairs = std::getenv("INKLING_SAGE_PAIRS") && std::atoi(std::getenv("INKLING_SAGE_PAIRS")) > 0;
    if (pairs && kt == 1 && vt == 1)
        quant_cache_q8_pairs<<<dim3(keys / 64, h), threads, 0, stream>>>(k, v, k8, v8, kscale, h, span);
    else
        quant_cache<<<dim3(keys / 64, h), threads, 0, stream>>>(k, v, k8, v8, kscale, h, keys, kt, vt, span);
}
bool sage_far_stripe(const char *k, const char *v, __half *qs, __half *ks, __half *vs, __half *out, float *lse,
                     int qr, int heads, int keys, int splits, int kt, int vt, float scale, cudaStream_t stream, int real_rows, float* accumulated, float* near_lse, bool cache_ready) {
    const int h = heads / 3, span = keys / splits;
    auto *q8 = reinterpret_cast<int8_t *>(qs), *k8 = reinterpret_cast<int8_t *>(ks), *v8 = reinterpret_cast<int8_t *>(vs);
    auto *qscale = reinterpret_cast<float *>(q8 + qr * h * D), *kscale = reinterpret_cast<float *>(k8 + keys * h * D);
    if (!cache_ready) sage_pack_cache(k,v,ks,vs,heads,keys,splits,kt,vt,stream);
    constexpr auto buffered = sage_attn<128, true, ComputeUnit::kCudaCore>;
    constexpr auto direct = sage_attn<128, false, ComputeUnit::kCudaCore>;
    static const bool use_direct = std::getenv("INKLING_SAGE_DIRECT") != nullptr;
    static const int bulk_topology = std::getenv("INKLING_SAGE_GEOMETRY") ? std::atoi(std::getenv("INKLING_SAGE_GEOMETRY")) : 0;
    static const int warm_topology = std::getenv("INKLING_TOOL_GEOMETRY") ? std::atoi(std::getenv("INKLING_TOOL_GEOMETRY")) : -1;
    const int topology = warm_topology >= 0 && real_rows > 0 && real_rows <= 1536 ? warm_topology : bulk_topology;
    int tile = topology == 1 || topology == 3 ? 64 : 128;
    auto kernel = use_direct ? direct : buffered;
    if (topology == 1) kernel = sage_attn<64, true, ComputeUnit::kCudaCore>;
    if (topology == 2) kernel = sage_attn<128, true, ComputeUnit::kTensorCore>;
    if (topology == 3) kernel = sage_attn<64, true, ComputeUnit::kTensorCore>;
    int warp_q=32;
    if(topology==4){
        warp_q=16;
        tile=qr<=384?32:64;
        kernel=tile==32?sage_attn<32,true,ComputeUnit::kCudaCore,16>:sage_attn<64,true,ComputeUnit::kCudaCore,16>;
    }
    int key_warps=1;
    static const int dual = [] {
        const char* value=std::getenv("INKLING_SAGE_KEY_WARPS");
        return value ? std::atoi(value) : 0;
    }();
    static const int warm_key_warps=[] {
        const char* value=std::getenv("INKLING_TOOL_KEY_WARPS");
        return value ? std::atoi(value) : -1;
    }();
    const int selected_key_warps=warm_key_warps>=0 && real_rows>0 && real_rows<=1536 ? warm_key_warps : dual;
    if (selected_key_warps == 2 || selected_key_warps == 3) {
        key_warps=2;
        warp_q=selected_key_warps==2 ? 32 : 16;
        tile=64;
        kernel=selected_key_warps==2 ? sage_attn<64,true,ComputeUnit::kCudaCore,32,false,128>
                       : sage_attn<64,true,ComputeUnit::kCudaCore,16,false,128>;
    }
    static const int half_partials=[] {
        const char* value=std::getenv("INKLING_SAGE_PV_HALF");
        return value ? std::atoi(value) : 0;
    }();
    if (half_partials && key_warps==1 && topology==1) {
        // Convert each 64-key tensor-core partial back to FP32 before online softmax merges it.
        kernel=half_partials==2 ? sage_attn<64,true,ComputeUnit::kTensorCore,32,false,64,true>
                                : sage_attn<64,true,ComputeUnit::kCudaCore,32,false,64,true>;
        if (half_partials==3) kernel=sage_attn<64,true,ComputeUnit::kCudaCore,32,false,64,true,4>;
        if (half_partials==4) kernel=sage_attn<64,true,ComputeUnit::kCudaCore,32,false,64,true,8>;
        if (half_partials==5) kernel=sage_attn<64,true,ComputeUnit::kCudaCore,32,false,64,true,0,true>;

    }
    int smem = (tile + 128*key_warps) * D;
    static const bool merge = [] {
        const char* mode = std::getenv("INKLING_SAGE_MERGE");
        return mode && std::atoi(mode);
    }();
    if (merge && !half_partials && key_warps==1 && splits == 1 && accumulated && near_lse && (topology == 1 || topology == 4)) {
        auto merged = sage_attn<64,true,ComputeUnit::kCudaCore,32,true>;
        if (topology == 4) merged = tile == 32 ? sage_attn<32,true,ComputeUnit::kCudaCore,16,true>
                                              : sage_attn<64,true,ComputeUnit::kCudaCore,16,true>;
        merged<<<dim3(qr / tile,h),dim3(32,tile / warp_q),smem,stream>>>(
            q8,k8,v8,out,lse,qscale,kscale,nullptr,nullptr,qr,span,1,0,h*D,D,span*h*D,h*D,D,
            span*h*D,span*D,span,qr*h*D,h*D,D,InklingStripeMerge{scale,(uint32_t)(real_rows*3),accumulated,near_lse});
        return true;
    }
    kernel<<<dim3(qr / tile, h, splits), dim3(32, tile / warp_q * key_warps), smem, stream>>>(
        q8, k8, v8, out, lse, qscale, kscale, nullptr, nullptr, qr, span, 1, 0, h * D, D, span * h * D, h * D, D,
        span * h * D, span * D, span, qr * h * D, h * D, D, scale);
    return false;
}
