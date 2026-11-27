#include "marlin_prefill.h"
#include "ggml.h"
#include "ggml-cuda.h"
#include <cstdlib>
#include <cstdio>
#include <dlfcn.h>
#include <stdexcept>

struct MarlinLayer {
    using Create = void* (*)(const char*,const char*,float,float);
    using Run = int (*)(void*,const float*,const int*,const float*,float*,void*);
    using Destroy = void (*)(void*);
    void* library = nullptr;
    void* data = nullptr;
    Run run = nullptr;
    Destroy destroy = nullptr;
    ggml_cuda_custom_op op{};
    ~MarlinLayer() {
        if (data) destroy(data);
        if (library) dlclose(library);
    }
};
namespace {
void gpu(ggml_tensor* dst,void* stream,void* userdata) {
    auto& m=*static_cast<MarlinLayer*>(userdata);
    const int status=m.run(m.data,static_cast<const float*>(dst->src[0]->data),
                           static_cast<const int*>(dst->src[1]->data),static_cast<const float*>(dst->src[2]->data),
                           static_cast<float*>(dst->data),stream);
    if(status) GGML_ABORT("Marlin prefill kernel launch failed with CUDA error %d",status);
}
void cpu(ggml_tensor*,int,int,void*) {GGML_ABORT("Marlin prefill requires a CUDA backend");}
}
std::shared_ptr<MarlinLayer> load_marlin_layer(const std::string& model,float beta,float limit) {
    const char* path=std::getenv("INKLING_MARLIN_PREFILL_PLUGIN");
    if(!path || !*path)return {};
    const char* weights=std::getenv("INKLING_MARLIN_PREFILL_DATA");
    if(!weights)throw std::runtime_error("INKLING_MARLIN_PREFILL_DATA must identify packed expert weights");
    auto state=std::make_shared<MarlinLayer>();
    state->library=dlopen(path,RTLD_NOW|RTLD_LOCAL);
    if(!state->library) throw std::runtime_error(dlerror());
    auto create=reinterpret_cast<MarlinLayer::Create>(dlsym(state->library,"marlin_prefill_create_v1"));
    state->run=reinterpret_cast<MarlinLayer::Run>(dlsym(state->library,"marlin_prefill_run_v1"));
    state->destroy=reinterpret_cast<MarlinLayer::Destroy>(dlsym(state->library,"marlin_prefill_destroy_v1"));
    if(!create || !state->run || !state->destroy)throw std::runtime_error("incompatible Marlin prefill plugin");
    state->data=create(weights,model.c_str(),beta,limit);
    if(!state->data)throw std::runtime_error("could not initialize Marlin layer 0");
    state->op={GGML_CUDA_CUSTOM_MAGIC,gpu,state.get()};
    return state;
}
ggml_tensor* marlin_prefill(ggml_context* c,MarlinLayer* state,ggml_tensor* x,ggml_tensor* ids,ggml_tensor* w) {
    GGML_ASSERT(x->type==GGML_TYPE_F32 && x->ne[0]==2304 && x->ne[1]==2048);
    GGML_ASSERT(ids->type==GGML_TYPE_I32 && ids->ne[0]==8 && ids->ne[1]==2048);
    GGML_ASSERT(w->type==GGML_TYPE_F32 && ggml_nelements(w)==8*2048);
    ggml_tensor* inputs[]={ggml_is_contiguous(x)?x:ggml_cont(c,x),ggml_is_contiguous(ids)?ids:ggml_cont(c,ids),
                           ggml_is_contiguous(w)?w:ggml_cont(c,w)};
    auto* result=ggml_custom_4d(c,GGML_TYPE_F32,2304,2048,1,1,inputs,3,cpu,1,&state->op);
    ggml_set_name(result,"inkling.marlin.layer0");
    return result;
}
