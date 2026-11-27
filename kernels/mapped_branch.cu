#include "mapped_branch.h"
#include <cstdint>

namespace {
template<class T>
__global__ void swap_history(T* __restrict__ device,T* __restrict__ mapped,size_t put,size_t get) {
    const auto end=put>get?put:get;
    for(size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;index<end;index+=size_t(gridDim.x)*blockDim.x) {
        T old_device{}, old_host{};
        if(index<get)old_device=device[index];
        if(index<put)old_host=mapped[index];
        if(index<get)mapped[index]=old_device;
        if(index<put)device[index]=old_host;
    }
}
}
cudaError_t inkling_exchange_mapped(void* device,void* host_alias,size_t to_device,size_t to_host,cudaStream_t stream) {
    if((reinterpret_cast<uintptr_t>(device)|reinterpret_cast<uintptr_t>(host_alias)|to_device|to_host)%16==0)
        swap_history<<<128,256,0,stream>>>(static_cast<uint4*>(device),static_cast<uint4*>(host_alias),to_device/16,to_host/16);
    else
        swap_history<<<128,256,0,stream>>>(static_cast<uint8_t*>(device),static_cast<uint8_t*>(host_alias),to_device,to_host);
    return cudaGetLastError();
}
