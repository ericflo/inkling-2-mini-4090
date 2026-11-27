#pragma once
#include <cstdint>
#include <filesystem>
#include <functional>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define XXH_INLINE_ALL
#include "../vendor/llama-pinned/vendor/hash/xxhash/xxhash.h"

// One byte-identical digest for any read chunk size. Cancellation stays responsive
// on large files and the catalogue continues to verify every payload byte.
inline bool inkling_xxh3_file(const std::filesystem::path& file,uint64_t& bytes,uint64_t& hash,
                             const std::function<bool()>& cancel) {
    const int fd=open(file.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    if(fd<0)return false;
    struct stat info{};
    const bool valid=fstat(fd,&info)==0 && S_ISREG(info.st_mode) && info.st_nlink==1 && info.st_size>=0;
    bytes=valid?uint64_t(info.st_size):0;
    void* mapping=valid && bytes?mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0):MAP_FAILED;
    close(fd);
    if(!valid || (bytes && mapping==MAP_FAILED))return false;
    XXH3_state_t state;
    XXH3_INITSTATE(&state);
    XXH3_64bits_reset(&state);
    if(bytes)madvise(mapping,bytes,MADV_SEQUENTIAL);
    bool ok=true;
    for(size_t offset=0;offset<bytes;) {
        if(cancel && cancel()){ok=false;break;}
        size_t count=std::min<size_t>(size_t(8)<<20,bytes-offset);
        if(XXH3_64bits_update(&state,static_cast<const char*>(mapping)+offset,count)!=XXH_OK){ok=false;break;}
        offset+=count;
    }
    hash=XXH3_64bits_digest(&state);
    if(bytes)munmap(mapping,bytes);
    return ok;
}
#endif
