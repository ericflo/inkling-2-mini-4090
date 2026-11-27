#include "flashinfer_quality.h"
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>

namespace {
using Evaluate=int (*)(void*,const float*,const char*,const char*,const int64_t*,const float*,const float*,const float*,
                       float*,int,int,int,int,float);
using Prepare=int (*)(const char*,const char*,int,int,int);
struct Diagnostic {
    Evaluate evaluate=nullptr;
    Prepare prepare=nullptr;
    void (*reset)()=nullptr;
    Diagnostic() {
        const char* path=std::getenv("INKLING_FA2_QUALITY_PLUGIN");
        if(!path || !*path)return;
        void* lib=dlopen(path,RTLD_NOW|RTLD_LOCAL);
        if(!lib)throw std::runtime_error(dlerror());
        evaluate=reinterpret_cast<Evaluate>(dlsym(lib,"inkling_fa2_test_v1"));
        reset=reinterpret_cast<void(*)()>(dlsym(lib,"inkling_fa2_new_request"));
        prepare=reinterpret_cast<Prepare>(dlsym(lib,"inkling_fa2_prepare_slot"));
        if(!evaluate || (std::getenv("INKLING_FA2_GRAPH_SLOT") && !prepare))
            throw std::runtime_error("FlashInfer experiment entry point missing");
    }
};
Diagnostic& diagnostic(){static Diagnostic instance;return instance;}
}
void inkling_fa2_request_boundary(){auto fn=diagnostic().reset;if(fn)fn();}
void inkling_fa2_prepare_slot(const char* k,const char* v,int slot,int cells,int extent) {
    auto fn=diagnostic().prepare;
    if(fn && fn(k,v,slot,cells,extent)<0)throw std::runtime_error("FlashInfer prefix preparation failed");
}
bool inkling_fa2_quality(void* stream,const float* q,const char* k,const char* v,const int64_t* pos,
             const float* rel,const float* rt,const float* sinks,float* part,int t,int cells,int splits,int extent,float scale) {
    auto fn=diagnostic().evaluate;
    if(!fn)return false;
    int used=fn(stream,q,k,v,pos,rel,rt,sinks,part,t,cells,splits,extent,scale);
    if(used<0)throw std::runtime_error("FlashInfer attention quality experiment failed");
    return used>0;
}
