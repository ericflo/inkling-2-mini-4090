#pragma once
#include <cuda_runtime.h>
#include <cstdlib>

inline bool inkling_q8_pages() {
    static const bool enabled=[] {
        const char* flag=std::getenv("INKLING_PAGE_LAYOUT");
        return flag && std::atoi(flag)>0 && !std::getenv("INKLING_AUDIT_PAGES");
    }();
    return enabled;
}
cudaError_t inkling_reorder_q8_pages(void* k,void* v,int start_page,int count,bool pack,cudaStream_t stream);
