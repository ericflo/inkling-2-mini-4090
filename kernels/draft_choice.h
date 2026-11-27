#pragma once
struct ggml_context;
struct ggml_tensor;
ggml_tensor* inkling_sparse_fold(ggml_context*,ggml_tensor* weights,ggml_tensor* latent,
                                 ggml_tensor* bias,ggml_tensor* base,float gap);
// The two result words contain the chosen original token ID and the FP32 softmax denominator.
ggml_tensor* inkling_draft_choice(ggml_context*,ggml_tensor* dot,ggml_tensor* bias,ggml_tensor* baseline,
                                  ggml_tensor* original_ids,float softcap);
