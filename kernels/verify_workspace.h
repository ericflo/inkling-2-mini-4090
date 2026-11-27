#pragma once
#include <cstddef>

// ggml normally gives each retained graph a distinct compute buffer. These hooks
// are for a single synchronous target with mutually exclusive verification graphs.
extern "C" void inkling_verify_workspace_begin(const void* group, const void* graph, size_t capacity);
extern "C" void inkling_verify_workspace_end();

class VerifyWorkspaceScope {
public:
    VerifyWorkspaceScope(const void* group, const void* graph, size_t bytes) : enabled(graph && bytes) {
        if (enabled) inkling_verify_workspace_begin(group, graph, bytes);
    }
    ~VerifyWorkspaceScope() { if (enabled) inkling_verify_workspace_end(); }
    VerifyWorkspaceScope(const VerifyWorkspaceScope&) = delete;
    VerifyWorkspaceScope& operator=(const VerifyWorkspaceScope&) = delete;
private:
    bool enabled;
};
