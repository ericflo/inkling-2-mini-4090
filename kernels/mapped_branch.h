#pragma once
#include <cstddef>
#include <cuda_runtime_api.h>
cudaError_t inkling_exchange_mapped(void* device,void* host_alias,size_t to_device,size_t to_host,cudaStream_t stream);
