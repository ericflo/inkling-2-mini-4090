// Diagnostics only. Measure page selection on the actual queries at the end of a long prompt.
// One warp visits a 64-token page and one query head. Metrics are independent of target inference.
__global__ void inkling_audit_pages(const float* q, const char* keys, const int64_t* positions,
        const float* rel, const float* rt, float4* records, int T, int heads, int kv_heads,
        int cells, size_t head_stride, size_t cell_stride, float scale, int extent, int nrel) {
    constexpr int page = 64;
    const int lane = threadIdx.x, head = blockIdx.y;
    const int first = blockIdx.x * page;
    const int pos = static_cast<int>(positions[T-1]);
    const int valid = min(page, min(cells, pos+1)-first);
    if(valid<=0) {
        if(lane==0) records[head*gridDim.x+blockIdx.x]=make_float4(-INFINITY,0,-INFINITY,-INFINITY);
        return;
    }
    const size_t query = (size_t)(T-1)*heads+head;
    float qr[4], low[4], high[4], dot_sum=0, peak=-INFINITY, weight=0, max_bias=-INFINITY;
#pragma unroll
    for(int i=0;i<4;++i){qr[i]=q[query*128+32*i+lane]*scale; low[i]=INFINITY; high[i]=-INFINITY;}
    for(int cell=0;cell<valid;++cell) {
        const char* row=keys+(size_t)(first+cell)*cell_stride+(size_t)(head/(heads/kv_heads))*head_stride;
        float dot=0;
#pragma unroll
        for(int k=0;k<4;++k) {
            const float key=kv_at(row,32*k+lane,1);
            low[k]=fminf(low[k],key); high[k]=fmaxf(high[k],key);
            dot=fmaf(key,qr[k],dot);
        }
        const int dist=min(extent,pos-first-cell);
        const float bias=warp_sum(lane<nrel?rel[(size_t)dist*nrel+lane]*rt[query*nrel+lane]:0.f);
        const float score=warp_sum(dot)+bias;
        max_bias=fmaxf(max_bias,bias);
        dot_sum+=score;
        const float maximum=fmaxf(peak,score);
        weight=fmaf(weight,expf(peak-maximum),expf(score-maximum));
        peak=maximum;
    }
    float bound=0;
#pragma unroll
    for(int i=0;i<4;++i)bound=fmaf(qr[i],qr[i]>=0?high[i]:low[i],bound);
    bound=warp_sum(bound)+max_bias;
    if(lane==0)records[head*gridDim.x+blockIdx.x]=make_float4(peak,weight,bound,dot_sum/valid);
}
static void inkling_audit_save(const char* prefix, cudaStream_t stream, const ggml_tensor* q, const ggml_tensor* k,
        const int64_t* pos, const float* rel, const float* rt, float scale, int extent, int nrel) {
    static int n=0;
    if(n>=24)return;
    cudaStreamCaptureStatus status;
    if(cudaStreamIsCapturing(stream,&status)!=cudaSuccess || status!=cudaStreamCaptureStatusNone)return;
    const int cells=k->ne[2], heads=q->ne[1], pages=(cells+63)/64, T=q->ne[2];
    float4* scratch=nullptr;
    std::vector<float4> rows((size_t)pages*heads);
    const size_t bytes=rows.size()*sizeof(float4);
    if(cudaMalloc(&scratch,bytes)!=cudaSuccess){std::fprintf(stderr,"attention audit allocation failed\n");return;}
    inkling_audit_pages<<<dim3(pages,heads),32,0,stream>>>((const float*)q->data,(const char*)k->data,pos,
        rel,rt,scratch,T,heads,k->ne[1],cells,k->nb[1],k->nb[2],scale,extent,nrel);
    int64_t actual_pos;
    auto ok=cudaMemcpyAsync(rows.data(),scratch,bytes,cudaMemcpyDeviceToHost,stream);
    if(ok==cudaSuccess)ok=cudaMemcpyAsync(&actual_pos,pos+T-1,sizeof(actual_pos),cudaMemcpyDeviceToHost,stream);
    if(ok==cudaSuccess)ok=cudaStreamSynchronize(stream);
    cudaFree(scratch);
    if(ok!=cudaSuccess){std::fprintf(stderr,"attention audit copy failed\n");return;}
    char name[2048];
    const int size=std::snprintf(name,sizeof(name),"%s-%02d-%lld-%d-%d-%d.f32",prefix,n++,(long long)actual_pos,heads,pages,extent);
    if(size>0 && size<(int)sizeof(name)){
        if(auto* fp=std::fopen(name,"wb")) {std::fwrite(rows.data(),sizeof(float4),rows.size(),fp);std::fclose(fp);}
    }
}
