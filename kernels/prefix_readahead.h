#pragma once
#include "prefix_digest.h"
#if defined(__linux__)
#include <algorithm>
#include <cerrno>
#include <future>
#include <vector>

inline bool inkling_xxh3_parallel_file(const std::filesystem::path& path,uint64_t& bytes,uint64_t& hash,
                                       const std::function<bool()>& cancel,int lanes) {
    struct Fd { int value; ~Fd(){if(value>=0)close(value);} } file{open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW)};
    if(file.value<0)return false;
    struct stat info{};
    if(fstat(file.value,&info)!=0 || !S_ISREG(info.st_mode) || info.st_nlink!=1 || info.st_size<0)return false;
    bytes=uint64_t(info.st_size);
    const size_t chunk=size_t(8)<<20;
    struct Block {
        std::vector<uint8_t> data;
        size_t count=0;
        std::future<bool> ready;
    };
    // Each offset is read independently. Consume slots in the original order to
    // produce exactly the same digest as the mapped reader on every file size.
    std::vector<Block> ring(std::clamp(lanes,1,8));
    XXH3_state_t state;
    XXH3_INITSTATE(&state);
    XXH3_64bits_reset(&state);
    size_t next=0;
    auto launch=[&](Block& b){
        const size_t start=next;
        b.count=std::min<uint64_t>(chunk,bytes-start);
        next+=b.count;
        b.data.resize(b.count);
        const int fd=file.value;
        b.ready=std::async(std::launch::async,[&b,start,fd] {
            size_t read_bytes=0;
            while(read_bytes<b.count){
                const ssize_t n=pread(fd,b.data.data()+read_bytes,b.count-read_bytes,off_t(start+read_bytes));
                if(n<0 && errno==EINTR)continue;
                if(n<=0)return false;
                read_bytes+=size_t(n);
            }
            return true;
        });
    };
    for(auto& b:ring)if(next<bytes)launch(b);
    for(size_t done=0,ordinal=0;done<bytes;++ordinal){
        auto& b=ring[ordinal%ring.size()];
        if(!b.ready.get() || (cancel && cancel()))return false;
        if(XXH3_64bits_update(&state,b.data.data(),b.count)!=XXH_OK)return false;
        done+=b.count;
        if(next<bytes)launch(b);
    }
    hash=XXH3_64bits_digest(&state);
    return true;
}
#endif
