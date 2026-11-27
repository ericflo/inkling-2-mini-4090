// Prompt controller elementwise passes. The two low-rank contractions stay in
// ggml, which can batch them across every token and controller in a chunk.
template <bool finish>
__global__ void k_prompt_ctrl(CtrlIn cur, CtrlIn msg, const float *gf, const float *weight, int weight_stride,
                              float *out, int E, int T, float eps) {
    const int t = blockIdx.x, k = blockIdx.y;
    const size_t row = size_t(k) * T + t;
    const int side = blockIdx.z;
    const float *a = cur.p + t * cur.st + k * cur.sk;
    const float *b = msg.p + t * msg.st + k * msg.sk;
    const float *src = side ? b : a;
    __shared__ float warp_sums[8];
    extern __shared__ float blend[];
    float sum = 0.f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        float v;
        if constexpr (finish) {
            const float gain = tanhf(gf[row * 2 * E + c]);
            const float forget = tanhf(gf[row * 2 * E + E + c]);
            v = __fadd_rn(__fsub_rn(a[c], __fmul_rn(forget, a[c])), __fmul_rn(gain, b[c]));
            blend[c] = v;
        } else
            v = src[c];
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum(sum);
    if (!(threadIdx.x % 32))
        warp_sums[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float part = threadIdx.x < 8 ? warp_sums[threadIdx.x] : 0.f;
        part = warp_sum(part);
        if (!threadIdx.x)
            warp_sums[0] = rsqrtf(part / E + eps);
    }
    __syncthreads();
    float *target = finish ? out + row * E : out + (row * 2 + side) * E;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        if constexpr (finish)
            target[c] = __fmul_rn(__fmul_rn(blend[c], warp_sums[0]), weight[k * weight_stride + c]);
        else
            target[c] = src[c] * warp_sums[0];
    }
}

template <bool finish> void prompt_ctrl_cuda(ggml_tensor *dst, void *stream, void *) {
    const auto *a = dst->src[0], *b = dst->src[1];
    const int E = b->ne[0], T = b->ne[1], K = b->ne[2];
    const float *gf = finish ? (const float *)dst->src[2]->data : nullptr;
    const float *w = finish ? (const float *)dst->src[3]->data : nullptr;
    k_prompt_ctrl<finish>
        <<<dim3(T, K, finish ? 1 : 2), 256, finish ? E * sizeof(float) : 0, (cudaStream_t)stream>>>(
            ctrl_in(a, K), ctrl_in(b, K), gf, w, finish ? ctrl_wk(dst->src[3], E) : 0, (float *)dst->data, E, T,
            finish ? param<float>(dst, 0) : 1e-6f);
}
template <bool finish> void prompt_ctrl_cpu(ggml_tensor *dst, int ith, int nth, void *) {
    const auto *a = dst->src[0], *b = dst->src[1];
    const int E = b->ne[0], T = b->ne[1], K = b->ne[2];
    const int n = finish ? 1 : 2;
    for (int block = ith; block < n * T * K; block += nth) {
        const int row = block / n, side = block % n, t = row % T, k = row / T;
        float *out = (float *)dst->data + size_t(block) * E;
        const auto *gf = finish ? (const float *)dst->src[2]->data + size_t(row) * 2 * E : nullptr;
        float sum = 0.f;
        for (int c = 0; c < E; c++) {
            float v = ctrl_at(side ? b : a, K, c, t, k);
            if constexpr (finish)
                v = (v - std::tanh(gf[E + c]) * v) + std::tanh(gf[c]) * ctrl_at(b, K, c, t, k);
            out[c] = v;
            sum += v * v;
        }
        float scale = 1.f / std::sqrt(sum / E + (finish ? param<float>(dst, 0) : 1e-6f));
        for (int c = 0; c < E; c++) {
            out[c] *= scale;
            if constexpr (finish)
                out[c] *= ((const float *)dst->src[3]->data)[k * ctrl_wk(dst->src[3], E) + c];
        }
    }
}
ggml_cuda_custom_op prompt_pack_op{GGML_CUDA_CUSTOM_MAGIC, prompt_ctrl_cuda<false>, nullptr};
ggml_cuda_custom_op prompt_blend_op{GGML_CUDA_CUSTOM_MAGIC, prompt_ctrl_cuda<true>, nullptr};
