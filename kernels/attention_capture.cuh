// Optional numerical benchmark input. Save the first and eighth global attention
// visits in a held-out, eight-position decode batch. Completion metadata is written last.
static void capture_attention_inputs(const char* dir, cudaStream_t stream, const ggml_tensor* q,
        const ggml_tensor* k,const ggml_tensor* v,const int64_t* pos,const float* rel,
        const float* rt,const float* sinks,int extent,int nrel,float scale) {
    static int visit=0;
    if(visit>=8 || q->ne[2]!=8 || k->ne[2]<254000 || k->nb[1]!=136 || v->nb[1]!=136
       || k->nb[2]!=1088 || v->nb[2]!=1088 || q->ne[1]!=24 || nrel!=16)return;
    cudaStreamCaptureStatus status;
    if(cudaStreamIsCapturing(stream,&status)!=cudaSuccess || status!=cudaStreamCaptureStatusNone)return;
    int index=visit++;
    if(index!=0 && index!=7)return;
    int64_t positions[8];
    if(cudaMemcpyAsync(positions,pos,sizeof(positions),cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
       cudaStreamSynchronize(stream)!=cudaSuccess)return;
    const auto rows=positions[7]+1;
    if(positions[0]<254000 || rows>k->ne[2] || rows!=positions[0]+8)return;
    const std::string stem=std::string(dir)+"/visit"+std::to_string(index)+"-";
    auto save=[&](const char* name,const void* src,size_t size) {
        const std::string path=stem+name;
        FILE* out=std::fopen(path.c_str(),"wb");
        if(!out)return false;
        std::vector<char> chunk(std::min(size,size_t(4)<<20));
        bool ok=true;
        for(size_t off=0;off<size && ok;off+=chunk.size()){
            size_t bytes=std::min(chunk.size(),size-off);
            ok=cudaMemcpyAsync(chunk.data(),static_cast<const char*>(src)+off,bytes,cudaMemcpyDeviceToHost,stream)==cudaSuccess
               && cudaStreamSynchronize(stream)==cudaSuccess && std::fwrite(chunk.data(),1,bytes,out)==bytes;
        }
        return std::fclose(out)==0 && ok;
    };
    bool complete=save("q.f32",q->data,8*24*128*4) && save("k.q8",k->data,rows*k->nb[2])
          && save("v.q8",v->data,rows*v->nb[2]) && save("rel.f32",rel,(extent+1)*nrel*4)
          && save("rt.f32",rt,8*24*nrel*4) && save("sinks.f32",sinks,8*24*4) && save("pos.i64",pos,8*8);
    if(complete){
        FILE* meta=std::fopen((stem+"meta.txt").c_str(),"w");
        if(meta){std::fprintf(meta,"%lld %d %d %.10g\n",(long long)rows,extent,nrel,scale);std::fclose(meta);}
    }
    std::fprintf(stderr,"Real attention capture visit %d, %lld rows, complete %d\n",index,(long long)rows,int(complete));
}
