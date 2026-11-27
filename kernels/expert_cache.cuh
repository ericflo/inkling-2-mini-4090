// A layer's mutable VRAM cache retains complete immutable expert matrices. Only
// the top-k experts are considered on a decode step. Hot experts bypass it.
__global__ void plan_expert_cache(const int *ids, const int *hot, const uintptr_t *gu, const uintptr_t *dn,
                                  char *cg, char *cd, int *state, uintptr_t *desc, int n, int k, int slots, int bg,
                                  int bd) {
    if (threadIdx.x)
        return;
    int *tags = state;
    int *age = state + slots;
    int stamp = ++state[2 * slots];
    for (int j = 0; j < k; ++j) {
        int e = ids[j];
        uintptr_t go = gu[e], do_ = dn[e], gs = 0, ds = 0;
        if (!hot[e]) {
            int slot = -1;
            for (int i = 0; i < slots; ++i)
                if (tags[i] == e + 1) {
                    slot = i;
                    break;
                }
            if (slot < 0) {
                int oldest = 0x7fffffff;
                for (int i = 0; i < slots; ++i) {
                    bool selected = false;
                    for (int u = 0; u < k; ++u)
                        selected |= tags[i] == ids[u] + 1;
                    if (!selected && age[i] < oldest) {
                        oldest = age[i];
                        slot = i;
                    }
                }
                tags[slot] = e + 1;
                gs = go;
                ds = do_;
                ++state[2 * slots + 1];
            } else
                ++state[2 * slots + 2];
            age[slot] = stamp;
            go = reinterpret_cast<uintptr_t>(cg + size_t(slot) * bg);
            do_ = reinterpret_cast<uintptr_t>(cd + size_t(slot) * bd);
        }
        desc[e] = go;
        desc[n + e] = do_;
        desc[2 * n + j] = gs;
        desc[3 * n + j] = ds;
    }
}
__global__ void fill_expert_cache(const uintptr_t *desc, const int *ids, int n, int bg, int bd) {
    const int j = blockIdx.y, side = blockIdx.z;
    const auto *src = reinterpret_cast<const uint4 *>(desc[(2 + side) * n + j]);
    if (!src)
        return;
    auto *dst = reinterpret_cast<uint4 *>(desc[side * n + ids[j]]);
    const int count = (side ? bd : bg) / sizeof(uint4);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}
void expert_cache_cuda(ggml_tensor *dst, void *stream, void *) {
    auto t = dst->src;
    const int n = t[1]->ne[0], k = t[0]->ne[0], slots = t[4]->ne[1];
    const int bg = t[4]->nb[1], bd = t[5]->nb[1];
    auto *desc = (uintptr_t *)dst->data;
    auto *ids = (const int *)t[0]->data;
    auto s = static_cast<cudaStream_t>(stream);
    plan_expert_cache<<<1, 1, 0, s>>>(ids, (const int *)t[1]->data, (const uintptr_t *)t[2]->data,
                                      (const uintptr_t *)t[3]->data, (char *)t[4]->data, (char *)t[5]->data,
                                      (int *)t[6]->data, desc, n, k, slots, bg, bd);
    fill_expert_cache<<<dim3(96, k, 2), 128, 0, s>>>(desc, ids, n, bg, bd);
}
void expert_cache_cpu(ggml_tensor *, int, int, void *) {
    GGML_ABORT("mapped expert cache requires the CUDA backend");
}
ggml_cuda_custom_op expert_cache_op{GGML_CUDA_CUSTOM_MAGIC, expert_cache_cuda, nullptr};
