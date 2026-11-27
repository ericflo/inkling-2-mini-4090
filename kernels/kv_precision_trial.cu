#include "kv_precision_trial.h"
#include "ggml.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {
__constant__ unsigned char restore[512];

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("KV precision trial: ") + cudaGetErrorString(status));
}

// Each warp handles the 32 coefficients of one Q8_0 block. Leave the two scale bytes intact.
__global__ void recode(unsigned char* key, unsigned char* value, int64_t blocks, bool keys, bool values) {
    const auto lane = threadIdx.x & 31;
    const auto block = (int64_t(blockIdx.x)*blockDim.x + threadIdx.x) / 32;
    if (block >= blocks) return;
    const auto offset = block*34 + 2 + lane;
    if (keys) key[offset] = restore[key[offset]];
    if (values) value[offset] = restore[256 + value[offset]];
}

class Trial final : public KvPrecisionTrial {
    std::vector<std::pair<ggml_tensor*,ggml_tensor*>> slots;
    int recent;
    bool keys = false;
    bool values = false;
    int64_t sealed = 0;
public:
    Trial(const char* path, int recent_rows, const decltype(slots)& tensors) : slots(tensors), recent(recent_rows) {
        std::array<unsigned char,512> lut;
        std::ifstream input(path, std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(lut.data()),lut.size()) || input.peek() != EOF)
            throw std::runtime_error("KV precision trial needs exactly 512 table entries");
        for (int i=0; i<256; ++i) {
            keys |= lut[i] != i;
            values |= lut[256+i] != i;
        }
        if (recent<0 || slots.empty()) throw std::runtime_error("invalid KV precision trial configuration");
        for (const auto& kv : slots) {
            auto* k=kv.first; auto* v=kv.second;
            if (k->type!=GGML_TYPE_Q8_0 || v->type!=k->type || !ggml_is_contiguous(k) || !ggml_is_contiguous(v)
                || k->nb[2]!=v->nb[2] || k->ne[2]!=v->ne[2] || k->nb[2]%34)
                throw std::runtime_error("KV precision trial requires equal contiguous Q8 rows");
        }
        check(cudaMemcpyToSymbol(restore,lut.data(),lut.size()));
        std::fprintf(stderr,"KV precision trial: %zu global slots, recent rows %d, keys %d values %d\n",slots.size(),recent,int(keys),int(values));
    }
    void seal_before(int64_t pos) override {
        const auto end = std::max<int64_t>(0,pos-recent)/256*256;
        if (end <= sealed) return;
        check(cudaDeviceSynchronize());
        for (const auto& kv : slots) {
            const auto row_bytes=kv.first->nb[2];
            const int64_t blocks=(end-sealed)*row_bytes/34;
            auto* k=static_cast<unsigned char*>(kv.first->data)+sealed*row_bytes;
            auto* v=static_cast<unsigned char*>(kv.second->data)+sealed*row_bytes;
            recode<<<(blocks+7)/8,256>>>(k,v,blocks,keys,values);
            check(cudaGetLastError());
        }
        check(cudaDeviceSynchronize());
        if (!sealed) std::fprintf(stderr,"KV precision trial: rounded first %lld old rows in each global slot\n",(long long)end);
        sealed=end;
    }
};
}
std::shared_ptr<KvPrecisionTrial> make_kv_precision_trial(
    const char* path,int recent,const std::vector<std::pair<ggml_tensor*,ggml_tensor*>>& slots) {
    return std::make_shared<Trial>(path,recent,slots);
}
