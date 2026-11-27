#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

struct DraftProbeSlot {
    int index;
    ggml_tensor* correction;
    ggml_tensor* latent;
};

inline void capture_draft_scores(const std::vector<DraftProbeSlot>& slots, ggml_tensor* base,
                                 ggml_tensor* bias, ggml_tensor* weights, int64_t position, float cap) {
    static const char* directory=std::getenv("INKLING_MARKOV_CAPTURE_DIR");
    if(!directory || position<200000 || slots.empty())return;
    static unsigned steps=0,samples=0;
    if(samples>=16 || steps++%13!=0)return;
    auto save=[&](const std::string& name,ggml_tensor* tensor,size_t offset,size_t bytes) {
        std::vector<char> data(bytes);
        ggml_backend_tensor_get(tensor,data.data(),offset,bytes);
        FILE* file=std::fopen((std::string(directory)+"/"+name).c_str(),"wb");
        if(!file)throw std::runtime_error("could not create draft score capture");
        const bool ok=std::fwrite(data.data(),1,bytes,file)==bytes;
        if(std::fclose(file)!=0 || !ok)throw std::runtime_error("incomplete draft score capture");
    };
    if(!samples) {
        if(weights->type!=GGML_TYPE_Q8_0 || !ggml_is_contiguous(weights))throw std::runtime_error("capture expects full Q8 folded weights");
        save("weights.q8",weights,0,ggml_nbytes(weights));
        save("bias.f32",bias,0,ggml_nbytes(bias));
    }
    for(const auto& slot:slots) {
        const std::string prefix=std::to_string(samples)+"-"+std::to_string(slot.index);
        const size_t bytes=ggml_nbytes(slot.correction);
        save(prefix+"-base.f32",base,slot.index*base->nb[1],bytes);
        save(prefix+"-correction.f32",slot.correction,0,bytes);
        save(prefix+"-latent.f32",slot.latent,0,ggml_nbytes(slot.latent));
    }
    FILE* metadata=std::fopen((std::string(directory)+"/steps.tsv").c_str(),"a");
    if(!metadata)throw std::runtime_error("could not append draft score metadata");
    std::fprintf(metadata,"%u %lld %lld %lld %.9g\n",samples,(long long)position,(long long)weights->ne[0],(long long)weights->ne[1],cap);
    if(std::fclose(metadata)!=0)throw std::runtime_error("incomplete draft score metadata");
    ++samples;
}
