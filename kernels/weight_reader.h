#pragma once
#include "prefix_stage.h"
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// The normal GGUF loader still owns tensor placement, overrides and parked
// weights. This path streams the same bytes into ordinary host and CUDA buffers.
class InklingWeightReader {
    FILE* file_;
    const uint8_t* mapped_=nullptr;
    size_t size_=0;
    std::unique_ptr<InklingPrefixCopy> pipeline_;
    const bool read_pinned_;
public:
    InklingWeightReader(FILE* file,const std::string& mode):file_(file),read_pinned_(mode=="read-pin") {
#if defined(__linux__)
        if(mode!="mapped" && mode!="mapped-pin" && !read_pinned_)throw std::invalid_argument("unknown INKLING_WEIGHT_IO mode");
        struct stat stat{};
        if(fstat(fileno(file),&stat)!=0 || !S_ISREG(stat.st_mode) || stat.st_size<=0)throw std::runtime_error("cannot stat GGUF weights");
        size_=size_t(stat.st_size);
        if(mode!="mapped")pipeline_=std::make_unique<InklingPrefixCopy>(size_t(16)<<20);
        if(!read_pinned_){
            void* data=mmap(nullptr,size_,PROT_READ,MAP_PRIVATE,fileno(file),0);
            if(data==MAP_FAILED)throw std::runtime_error("cannot map GGUF weights");
            mapped_=static_cast<const uint8_t*>(data);
        }
#else
        throw std::runtime_error("mapped GGUF reader requires Linux");
#endif
    }
    InklingWeightReader(const InklingWeightReader&)=delete;
    ~InklingWeightReader() {
#if defined(__linux__)
        pipeline_.reset();
        if(mapped_)munmap(const_cast<uint8_t*>(mapped_),size_);
#endif
    }
    void load(ggml_tensor* tensor,bool host,size_t offset,size_t count) {
        if(offset>size_ || count>size_-offset)throw std::runtime_error("GGUF tensor extends beyond the weight file");
        if(read_pinned_ && fseeko(file_,off_t(offset),SEEK_SET)!=0)throw std::runtime_error("cannot seek GGUF tensor");
        if(host) {
            if(mapped_)std::memcpy(tensor->data,mapped_+offset,count);
            else if(std::fread(tensor->data,1,count,file_)!=count)throw std::runtime_error("short GGUF host tensor");
        } else if(read_pinned_) {
            pipeline_->read_upload(static_cast<uint8_t*>(tensor->data),file_,count);
        } else if(pipeline_) {
            pipeline_->upload(static_cast<uint8_t*>(tensor->data),mapped_+offset,count);
        } else {
            ggml_backend_tensor_set(tensor,mapped_+offset,0,count);
        }
    }
    void finish(){if(pipeline_)pipeline_->finish();}
};
