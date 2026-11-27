// The generic Strata store owns its exact token index, atomic file writes, quota,
// checksums and writer thread. This adapter describes Inkling's full-Q8 state.
struct InklingDiskPrefix {
    std::unique_ptr<strata::core::prefix::Store> store;
    std::string identity;
    bool reading=false,writing=false,written=false;
    size_t minimum=200000;
    explicit InklingDiskPrefix(const Model& model,const std::string& file,int argc,char** argv,bool ordinary) {
#if defined(__linux__)
        const char* mode=std::getenv("INKLING_DISK_PREFIX_ROLE");
        if(!mode || !ordinary || model.dspark || model.kv_k!=GGML_TYPE_Q8_0 || model.kv_v!=GGML_TYPE_Q8_0 || inkling_q8_pages())return;
        reading=std::strcmp(mode,"read")==0 || std::strcmp(mode,"both")==0;
        writing=std::strcmp(mode,"write")==0 || std::strcmp(mode,"both")==0;
        if(!reading && !writing)return;
        auto config=strata::core::prefix::Config::from_env();
        if(config.directory.empty())return;
        const char* digest=std::getenv("INKLING_DISK_PREFIX_DIGEST");
        if(digest && std::strcmp(digest,"xxh3")==0) {
            const char* readers=std::getenv("INKLING_DISK_PREFIX_READERS");
            const int lanes=readers?std::clamp(std::atoi(readers),0,8):0;
            if(lanes)config.payload_digest=[lanes](const auto& path,auto& bytes,auto& hash,const auto& cancel) {
                return inkling_xxh3_parallel_file(path,bytes,hash,cancel,lanes);
            };
            else config.payload_digest=inkling_xxh3_file;
        }

        std::vector<std::string> fields;
        for(char** env=::environ;*env;++env){
            std::string entry=*env;
            if(entry.rfind("INKLING_",0) && entry.rfind("XOLOTL_",0) && entry.rfind("GGML_",0) && entry.rfind("CUDA_",0) && entry.rfind("CUBLAS_",0))continue;
            if(entry.rfind("INKLING_DISK_PREFIX_ROLE=",0)==0 || entry.rfind("INKLING_ENGINE_LOG=",0)==0 || entry.rfind("INKLING_DISK_PREFIX_MAP=",0)==0 || entry.rfind("INKLING_DISK_PREFIX_STAGE_MIB=",0)==0 || entry.rfind("INKLING_DISK_PREFIX_UPLOAD_MIB=",0)==0 || entry.rfind("INKLING_DISK_PREFIX_READERS=",0)==0 || entry.rfind("INKLING_WEIGHT_IO=",0)==0)continue;
            fields.push_back(std::move(entry));
        }
        std::sort(fields.begin(),fields.end());
        std::ostringstream description;
        description<<"xolotl-inkling-disk-v1 "<<model.n_ctx<<' '<<model.ring<<' '<<model.ubatch;
        for(int i=1;i<argc;++i)description<<' '<<std::strlen(argv[i])<<':'<<argv[i];
        for(const auto& field:fields)description<<' '<<field.size()<<':'<<field;
        identity=strata::core::prefix::model_identity("inkling2",description.str(),{file});
        if(identity.empty())return;
        store=std::make_unique<strata::core::prefix::Store>(std::move(config));
        std::fprintf(stderr,"Inkling disk prefix enabled=%d, compatible identity %s\n",int(store->enabled()),identity.c_str());
#endif
    }
    static size_t compact_bytes(const Model& m) {
        size_t n=0;
        for(const Slot& s:m.S){
            n+=ggml_nbytes(s.conv);
            if(s.swa)n+=m.hp.n_swa*(s.k_cache->nb[2]+s.v_cache->nb[2]);
        }
        return n;
    }
    static size_t total(const Model& m,size_t rows) {
        size_t n=m.ring_pos.size()*sizeof(int64_t)+compact_bytes(m);
        for(const Slot& s:m.S)if(!s.swa)n+=rows*(s.k_cache->nb[2]+s.v_cache->nb[2]);
        return n;
    }
    void save(Model& m,const Ckpt& c) {
        if(!writing || written || !store || !store->enabled() || c.pos<(int64_t)minimum || !c.compact || c.has_ds)return;
        std::vector<uint64_t> key(c.toks.begin(),c.toks.end());
        auto claim=store->claim_capture(identity,key);
        if(!claim)return;
        const size_t bytes=total(m,c.pos),compact=compact_bytes(m);
        auto reservation=store->reserve(bytes);
        if(!reservation || c.pinned_capacity!=compact || c.ring_pos.size()!=m.ring_pos.size())return;
        const auto start=Clock::now();
        const char* setting=std::getenv("INKLING_DISK_PREFIX_STAGE_MIB");
        const int stage=setting?std::clamp(std::atoi(setting),0,64):0;
        // Store owns a reservation throughout either path, including the asynchronous disk write.
        std::vector<uint8_t> regular;
        std::shared_ptr<uint8_t[]> uninitialized;
        std::unique_ptr<InklingPrefixCopy> pipeline;
        if(stage) {
            uninitialized.reset(new uint8_t[bytes]);
            pipeline=std::make_unique<InklingPrefixCopy>(size_t(stage)<<20);
        } else regular.resize(bytes);
        uint8_t* data=stage?uninitialized.get():regular.data();
        size_t off=c.ring_pos.size()*sizeof(int64_t);
        std::memcpy(data,c.ring_pos.data(),off);
        std::memcpy(data+off,c.pinned.get(),compact);off+=compact;
        for(const Slot& slot:m.S)if(!slot.swa)
            for(auto* tensor:{slot.k_cache,slot.v_cache}){
                const size_t n=c.pos*tensor->nb[2];
                if(pipeline) {
                    cudaPointerAttributes info{};
                    const auto status=cudaPointerGetAttributes(&info,tensor->data);
                    if(status==cudaSuccess && info.type==cudaMemoryTypeDevice)
                        pipeline->download(data+off,static_cast<const uint8_t*>(tensor->data),n);
                    else {
                        if(status!=cudaSuccess)cudaGetLastError();
                        ggml_backend_tensor_get(tensor,data+off,0,n);
                    }
                } else ggml_backend_tensor_get(tensor,data+off,0,n);
                off+=n;
            }
        if(off!=bytes)throw std::runtime_error("disk prefix size mismatch");
        if(pipeline) {
            pipeline->finish();
            std::vector<std::vector<uint64_t>> keys;keys.push_back(std::move(key));
            written=store->enqueue_file_keys_reserved(identity,std::move(keys),bytes,
                [snapshot=std::move(uninitialized),bytes](const std::string& path,std::string&){
                    std::ofstream out(path,std::ios::binary);
                    out.write(reinterpret_cast<const char*>(snapshot.get()),static_cast<std::streamsize>(bytes));
                    out.close();return bool(out);
                },std::move(reservation),std::move(claim));
        } else written=store->enqueue_reserved(identity,std::move(key),std::move(regular),std::move(reservation),std::move(claim));
        if(written)std::fprintf(stderr,"Inkling disk prefix captured %lld rows, %zu MiB in %.0f ms\n",(long long)c.pos,bytes>>20,ms_since(start));
    }
    size_t restore(Model& m,const std::vector<int32_t>& ids) {
        if(!reading || !store || !store->enabled() || ids.size()<=minimum)return 0;
        const auto start=Clock::now();
        std::vector<uint64_t> key(ids.begin(),ids.end());
#if defined(__linux__)
        const char* mapping=std::getenv("INKLING_DISK_PREFIX_MAP");
        if(mapping && std::strcmp(mapping,"1")==0) {
            auto file=store->find_file(identity,key,ids.size()-1,{},minimum-1);
            if(!file)return 0;
            const size_t rows=file->cells.size();
            if(rows<minimum || rows>=ids.size() || rows>(size_t)m.n_ctx)return 0;
            const size_t needed=total(m,rows);
            int fd=::open(file->path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
            if(fd<0)return 0;
            struct stat st{};
            const bool valid=fstat(fd,&st)==0 && S_ISREG(st.st_mode) && st.st_size>=0 && uint64_t(st.st_size)==needed;
            void* data=valid?mmap(nullptr,needed,PROT_READ,MAP_PRIVATE,fd,0):MAP_FAILED;
            ::close(fd);
            if(data==MAP_FAILED)return 0;
            // find_file holds the catalogue lease and has checked the entire payload.
            std::shared_ptr<uint8_t> mapping_owner(static_cast<uint8_t*>(data),[needed](uint8_t* p){munmap(p,needed);});
            madvise(data,needed,MADV_SEQUENTIAL);
            return restore_payload(m,rows,mapping_owner.get(),start);
        }
#endif
        auto found=store->find(identity,key,ids.size()-1,{},minimum-1);
        if(!found)return 0;
        const size_t rows=found->cells.size();
        if(rows<minimum || rows>=ids.size() || rows>(size_t)m.n_ctx || found->payload.size()!=total(m,rows))return 0;
        return restore_payload(m,rows,found->payload.data(),start);
    }
    size_t restore_payload(Model& m,size_t rows,uint8_t* payload,Clock::time_point start) {
        const auto transfer_start=Clock::now();
        const double lookup_ms=ms_since(start);
        Ckpt state;
        state.pos=rows;state.compact=true;state.ring_pos.resize(m.ring_pos.size());
        size_t off=state.ring_pos.size()*sizeof(int64_t);
        std::memcpy(state.ring_pos.data(),payload,off);
        for(auto n:state.ring_pos)if(n!=-1 && (n<(int64_t)rows-m.hp.n_swa || n>=(int64_t)rows))return 0;
        state.pinned_capacity=compact_bytes(m);
        // The private, validated record lives through the synchronous restore.
        state.pinned=std::shared_ptr<uint8_t>(payload+off,[](uint8_t*){});
        off+=state.pinned_capacity;
        if(m.virtual_kv)m.virtual_kv->ensure(rows);
        const char* setting=std::getenv("INKLING_DISK_PREFIX_UPLOAD_MIB");
        const int stage=setting?std::clamp(std::atoi(setting),0,64):0;
        std::unique_ptr<InklingPrefixCopy> pipeline;
        if(stage)pipeline=std::make_unique<InklingPrefixCopy>(size_t(stage)<<20);
        for(Slot& s:m.S)if(!s.swa)
            for(auto* tensor:{s.k_cache,s.v_cache}){
                const size_t n=rows*tensor->nb[2];
                if(pipeline && ggml_backend_buffer_get_type(tensor->buffer)==ggml_backend_cuda_buffer_type(0))
                    pipeline->upload(static_cast<uint8_t*>(tensor->data),payload+off,n);
                else ggml_backend_tensor_set(tensor,payload+off,0,n);
                off+=n;
            }
        if(pipeline)pipeline->finish();
        ckpt_restore(m,state);
        std::fprintf(stderr,"Inkling disk prefix restored %zu rows, %zu MiB in %.0f ms (lookup and storage %.0f ms, state upload %.0f ms)\n",rows,off>>20,ms_since(start),lookup_ms,ms_since(transfer_start));
        return rows;
    }
};
