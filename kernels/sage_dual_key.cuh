// Two warps compute disjoint 64-key halves. Their online softmax states have
// different normalizers. Combine them once after the final value multiply.
if constexpr (num_warps_k == 2) {
  static_assert(CTA_K == 128 && WARP_K == 64 && CTA_Q <= 64);
  static_assert(return_lse && !merge_stripe && !fuse_v_scale && !fuse_v_mean);
  static_assert(std::is_same<DTypeOut, half>::value);
  __syncthreads();
  float* remote = reinterpret_cast<float*>(smem);
  float* remote_lse = remote + CTA_Q * head_dim;
  const uint32_t warp_q = get_warp_idx_q<num_warps_q, num_warps_k>();
  const bool secondary = get_warp_idx_k<num_warps_q, num_warps_k>() != 0;
  if (secondary) {
#pragma unroll
    for (uint32_t fq=0; fq<num_tiles_q; ++fq) {
#pragma unroll
      for (uint32_t upper=0; upper<2; ++upper) {
        const uint32_t row = warp_q * WARP_Q + fq * 16 + upper * 8 + lane_id / 4;
        if ((lane_id & 3) == 0)
          remote_lse[row] = m[fq][upper] + math::ptx_log2(d[fq][upper]);
#pragma unroll
        for (uint32_t fv=0; fv<num_tiles_v; ++fv) {
#pragma unroll
          for (uint32_t side=0; side<2; ++side) {
            const uint32_t col = fv * 16 + side * 8 + (lane_id & 3) * 2;
            const uint32_t r = side * 4 + upper * 2;
            *reinterpret_cast<float2*>(remote+row*head_dim+col) = make_float2(RO[fq][fv][r],RO[fq][fv][r+1]);
          }
        }
      }
    }
  }
  __syncthreads();
  if (!secondary) {
#pragma unroll
    for (uint32_t fq=0; fq<num_tiles_q; ++fq) {
#pragma unroll
      for (uint32_t upper=0; upper<2; ++upper) {
        const uint32_t row = warp_q * WARP_Q + fq * 16 + upper * 8 + lane_id / 4;
        const uint32_t global_row = bx * CTA_Q + row;
        if (global_row >= qo_len) continue;
        const float local = m[fq][upper]+math::ptx_log2(d[fq][upper]);
        const float other = remote_lse[row];
        const float peak = fmaxf(local,other);
        const float a = exp2f(local-peak), b = exp2f(other-peak), inv = 1.f/(a+b);
        if ((lane_id & 3) == 0) Lse[(batch_id*num_qo_heads+head_id)*qo_len+global_row]=peak+log2f(a+b);
        half* dst=O+batch_id*stride_bz_o+head_id*stride_h_o+global_row*stride_seq_o;
#pragma unroll
        for (uint32_t fv=0; fv<num_tiles_v; ++fv) {
#pragma unroll
          for (uint32_t side=0; side<2; ++side) {
            const uint32_t col = fv*16+side*8+(lane_id&3)*2, r=side*4+upper*2;
            const float2 value=*reinterpret_cast<float2*>(remote+row*head_dim+col);
            *reinterpret_cast<half2*>(dst+col)=__floats2half2_rn(
                fmaf(a,RO[fq][fv][r],b*value.x)*inv,
                fmaf(a,RO[fq][fv][r+1],b*value.y)*inv);
          }
        }
      }
    }
  }
  return;
}
