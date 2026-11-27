#pragma once
#include <memory>
struct PackedHead;
struct DraftColumnScreen;
struct ggml_context;
struct ggml_tensor;
std::shared_ptr<DraftColumnScreen> load_draft_column_screen(PackedHead*,int vocabulary);
ggml_tensor* draft_column_scores(ggml_context*,DraftColumnScreen*,ggml_tensor* hidden,ggml_tensor* bias);
