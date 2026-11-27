#include "draft_column_screen.h"
#include "packed_encoding.cuh"
#include "ggml.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
using inkling_head::Encoding;
using inkling_head::decode_pair;
constexpr int width=2304;
#include "column_screen.cuh"
template<typename T>std::vector<T> read_vector(const std::filesystem::path& path) {
    const size_t n=std::filesystem::file_size(path);
    if(!n || n%sizeof(T))throw std::runtime_error("incorrect size for "+path.string());
    std::vector<T> data(n/sizeof(T));
    std::ifstream file(path,std::ios::binary);
    if(!file.read(reinterpret_cast<char*>(data.data()),n))throw std::runtime_error("cannot read "+path.string());
    return data;
}
void check(cudaError_t result) {
    if(result!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(result));
}
}
struct DraftColumnScreen {
    inkling_head::WeightView source{};
    int rank=0,budget=0,vocab=0;
    float *mapping=nullptr,*latent=nullptr;
    int *groups=nullptr,*histogram=nullptr,*cut=nullptr;
    ggml_cuda_custom_op op{};
    ~DraftColumnScreen(){cudaFree(mapping);cudaFree(latent);cudaFree(groups);cudaFree(histogram);cudaFree(cut);}
};
namespace {
template<int Tokens>void run(const DraftColumnScreen& s,const float* x,const float* bias,float* scores,cudaStream_t st) {
    using namespace column_screen;
    project_hidden<<<dim3((s.rank+7)/8,Tokens),256,0,st>>>(s.mapping,x,s.latent,s.rank,Tokens);
    cheap_projection<Tokens><<<(s.vocab+7)/8,256,0,st>>>(s.source.weights,s.groups,s.latent,scores,s.rank,s.vocab);
    check(cudaMemsetAsync(s.histogram,0,bins*Tokens*sizeof(int),st));
    histogram<<<dim3(256,Tokens),256,0,st>>>(scores,bias,s.histogram,s.vocab);
    cutoff<<<Tokens,32,0,st>>>(s.histogram,s.cut,s.budget);
    refine<Tokens><<<(s.vocab+7)/8,256,0,st>>>(s.source.weights,reinterpret_cast<const float2*>(x),bias,s.cut,scores,s.vocab);
}
void gpu(ggml_tensor* out,void* queue,void* data) {
    const auto& s=*static_cast<DraftColumnScreen*>(data);
    const auto* x=static_cast<const float*>(out->src[0]->data);
    const auto* b=static_cast<const float*>(out->src[1]->data);
    auto* y=static_cast<float*>(out->data);auto st=static_cast<cudaStream_t>(queue);
    const int columns=out->ne[1];
    // Four positions share the same reads of the packed weight columns.
    for(int first=0;first<columns;first+=4) {
        const float* h=x+size_t(first)*width;float* o=y+size_t(first)*s.vocab;
        switch(std::min(4,columns-first)) {
            case 1:run<1>(s,h,b,o,st);break;
            case 2:run<2>(s,h,b,o,st);break;
            case 3:run<3>(s,h,b,o,st);break;
            case 4:run<4>(s,h,b,o,st);break;
        }
    }
}
void cpu(ggml_tensor* out,int ith,int nth,void* user) {
    auto* op=static_cast<ggml_cuda_custom_op*>(user);
    const auto& s=*static_cast<DraftColumnScreen*>(op->userdata);
    const auto* x=static_cast<const float*>(out->src[0]->data);
    auto* y=static_cast<float*>(out->data);
    for(int row=ith;row<s.vocab;row+=nth)for(int t=0;t<out->ne[1];++t){
        float sum=0;
        for(int j=0;j<width;++j){
            float w=ggml_bf16_to_fp32(ggml_bf16_t{s.source.original[size_t(row)*width+j]});
            sum=std::fma(w,x[t*width+j],sum);
        }
        y[size_t(t)*s.vocab+row]=sum;
    }
}
}
std::shared_ptr<DraftColumnScreen> load_draft_column_screen(PackedHead* head,int vocabulary){
    const char* name=std::getenv("INKLING_DRAFT_COLUMN_MAP");
    if(!head || !name || !*name)return {};
    auto s=std::make_shared<DraftColumnScreen>();s->source=inkling_head::view_weights(head);s->vocab=vocabulary;
    const auto prefix=std::string(name);
    auto groups=read_vector<int>(prefix+".i32");auto map=read_vector<float>(prefix+".f32");
    if(groups.empty() || groups.size()>36 || !std::is_sorted(groups.begin(),groups.end()) ||
            groups.front()<0 || groups.back()>=36 || std::adjacent_find(groups.begin(),groups.end())!=groups.end() ||
            map.size()!=groups.size()*64*width || s->vocab>s->source.rows || s->vocab<=0 ||
            !std::all_of(map.begin(),map.end(),[](float f){return std::isfinite(f);}))
        throw std::runtime_error("draft screen map dimensions or contents do not match this vocabulary projection");
    s->rank=groups.size()*64;
    const char* budget=std::getenv("INKLING_DRAFT_COLUMN_BUDGET");
    s->budget=budget?std::clamp(std::atoi(budget),1,s->vocab):std::min(8192,s->vocab);
    check(cudaMalloc(&s->mapping,map.size()*sizeof(float)));check(cudaMemcpy(s->mapping,map.data(),map.size()*sizeof(float),cudaMemcpyHostToDevice));
    check(cudaMalloc(&s->groups,groups.size()*sizeof(int)));check(cudaMemcpy(s->groups,groups.data(),groups.size()*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMalloc(&s->latent,s->rank*4*sizeof(float)));check(cudaMalloc(&s->histogram,column_screen::bins*4*sizeof(int)));
    check(cudaMalloc(&s->cut,4*sizeof(int)));
    s->op={GGML_CUDA_CUSTOM_MAGIC,gpu,s.get()};
    std::fprintf(stderr,"draft columns: %d of %d, then rescore at least %d of %d vocabulary rows per position\n",s->rank,width,s->budget,s->vocab);
    return s;
}
ggml_tensor* draft_column_scores(ggml_context* c,DraftColumnScreen* s,ggml_tensor* hidden,ggml_tensor* bias){
    GGML_ASSERT(s && hidden->type==GGML_TYPE_F32 && hidden->ne[0]==width && bias->type==GGML_TYPE_F32 &&
                bias->ne[0]==s->vocab && ggml_is_contiguous(bias));
    ggml_tensor* inputs[]={ggml_is_contiguous(hidden)?hidden:ggml_cont(c,hidden),bias};
    return ggml_custom_4d(c,GGML_TYPE_F32,s->vocab,hidden->ne[1],1,1,inputs,2,cpu,GGML_N_TASKS_MAX,&s->op);
}
