#include "virtual_kv.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

extern "C" ggml_backend_buffer_t inkling_wrap_cuda_address(int device,void* address,size_t bytes);
namespace {
void checked(CUresult err,const char* operation) {
    if(err==CUDA_SUCCESS)return;
    const char* detail=nullptr;
    cuGetErrorString(err,&detail);
    throw std::runtime_error(std::string(operation)+": "+(detail?detail:"CUDA driver error"));
}
size_t round_up(size_t value,size_t stride) { return (value+stride-1)/stride*stride; }

struct TensorMapping {
    ggml_tensor* tensor;
    CUmemAllocationProp properties{};
    CUdeviceptr address=0;
    size_t granularity=0,reserved=0,prefix=0;
    ggml_backend_buffer_t buffer=nullptr;
    std::vector<std::pair<CUdeviceptr,size_t>> mappings;
    explicit TensorMapping(ggml_tensor* t):tensor(t) {}
    ~TensorMapping() {
        if(buffer) ggml_backend_buffer_free(buffer);
        for(auto [start,bytes]:mappings)cuMemUnmap(start,bytes);
        if(address)cuMemAddressFree(address,reserved);
    }
    void map(size_t offset,size_t bytes) {
        if(!bytes)return;
        CUmemGenericAllocationHandle allocation;
        checked(cuMemCreate(&allocation,bytes,&properties,0),"allocate cache pages");
        const CUresult result=cuMemMap(address+offset,bytes,0,allocation,0);
        cuMemRelease(allocation);
        checked(result,"map cache pages");
        mappings.emplace_back(address+offset,bytes);
        CUmemAccessDesc access{};
        access.location=properties.location;
        access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        checked(cuMemSetAccess(address+offset,bytes,&access,1),"set cache access");
        checked(cuMemsetD8(address+offset,0,bytes),"clear cache pages");
    }
    void reserve(CUdevice device) {
        properties.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
        properties.location.id=device;
        checked(cuMemGetAllocationGranularity(&granularity,&properties,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"query cache page size");
        const size_t padded=ggml_backend_buft_get_alloc_size(ggml_backend_cuda_buffer_type(device),tensor);
        reserved=round_up(padded,granularity);
        checked(cuMemAddressReserve(&address,reserved,0,0,0),"reserve cache address");
        // ggml initializes quantized tensor padding at the end when binding the tensor.
        map(reserved-granularity,granularity);
        buffer=inkling_wrap_cuda_address(device,reinterpret_cast<void*>(address),reserved);
        if(!buffer) throw std::runtime_error("create CUDA cache buffer");
    }
    void ensure(size_t rows) {
        const size_t end=std::min(reserved-granularity,round_up(std::min<size_t>(rows,tensor->ne[2])*tensor->nb[2],granularity));
        if(end>prefix) {map(prefix,end-prefix);prefix=end;}
    }
    size_t discard_suffix(size_t rows) {
        const size_t keep = round_up(rows * tensor->nb[2], granularity);
        const size_t before = prefix;
        // Entry zero is the permanent mapping used by ggml for quantization padding.
        // Later entries are contiguous, in increasing order. Unmap whole allocations.
        while (mappings.size() > 1) {
            const auto [start, bytes] = mappings.back();
            const size_t offset = start - address;
            if (offset < keep) break;
            // This is optional reclamation. On a driver refusal, keep the mapping
            // recorded and let normal cache growth handle the remaining buffers.
            if (cuMemUnmap(start, bytes) != CUDA_SUCCESS) break;
            prefix = offset;
            mappings.pop_back();
        }
        return before - prefix;
    }
};
struct Cache final:VirtualKvCache {
    std::vector<std::unique_ptr<TensorMapping>> tensors;
    int64_t row_step=0,valid=0;
    size_t reserved_bytes() const override {
        size_t total=0;for(const auto& t:tensors)total+=t->reserved;return total;
    }
    void ensure(int64_t rows) override {
        if(rows<=valid)return;
        const size_t next=round_up(rows,row_step);
        for(const auto& t:tensors)t->ensure(next);
        valid=next;
    }
    void discard_suffix(int64_t retained_rows) override {
        // Small rewinds are common when Pi re-renders the previous reply.
        // A large rewind makes GiBs of obsolete allocations available to the next prompt.
        if (valid - retained_rows < 65536) return;
        checked(cuCtxSynchronize(), "finish using the previous cache");
        valid = round_up(retained_rows, row_step);
        size_t freed = 0;
        for (const auto& t : tensors) freed += t->discard_suffix(valid);
        if (freed) std::fprintf(stderr, "released %zu MiB of obsolete visual history KV\n", freed >> 20);
    }
};
}
std::shared_ptr<VirtualKvCache> reserve_virtual_kv(const std::vector<ggml_tensor*>& tensors,int row_step) {
    if(tensors.empty() || row_step<=0)return {};
    auto cache=std::make_shared<Cache>();cache->row_step=row_step;
    try {
        CUdevice device;checked(cuCtxGetDevice(&device),"identify cache device");
        int vmm=0;checked(cuDeviceGetAttribute(&vmm,CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,device),"query virtual memory support");
        if(!vmm)return {};
        for(auto* tensor:tensors) {
            auto mapping=std::make_unique<TensorMapping>(tensor);
            mapping->reserve(device);cache->tensors.push_back(std::move(mapping));
        }
    } catch(const std::exception& e) {
        std::fprintf(stderr,"virtual KV unavailable: %s; using ordinary cache storage\n",e.what());
        return {};
    }
    for(const auto& mapping:cache->tensors)
        if(ggml_backend_tensor_alloc(mapping->buffer,mapping->tensor,reinterpret_cast<void*>(mapping->address))!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("could not attach reserved CUDA cache storage");
    std::fprintf(stderr,"virtual KV reserved %zu MiB in %zu tensors; mapping increments %d rows\n",
                 cache->reserved_bytes()>>20,tensors.size(),row_step);
    return cache;
}
