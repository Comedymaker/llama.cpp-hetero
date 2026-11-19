#pragma once
#include "guided-head.h"
#include "ggml.h"
#include "ggml-backend.h"

// Install only on the Early context. Check failed after EVERY decode; a false
// callback return stops the current scheduler evaluation, not the process.
struct GuidedCallback {
    GuidedHead head;
    bool failed = false;
    bool allow_empty_outputs = false; // only initial prefill may contain zero-output microbatches
    size_t empty_prefill_calls = 0;
    size_t delta_calls = 0, exit_calls = 0;
    double delta_us = 0, exit_us = 0;
    bool record = false;
    int32_t root_token = -1;
    std::vector<float> last_gate, last_guidance, root_h, root_gate, root_guidance;
    static bool eval(ggml_tensor * t, bool ask, void * user) noexcept {
        if (!user || !t) return false;
        try { return eval_impl(t, ask, user); }
        catch (...) { static_cast<GuidedCallback *>(user)->failed = true; return false; }
    }
    static bool eval_impl(ggml_tensor * t, bool ask, void * user) {
        auto & self = *static_cast<GuidedCallback *>(user);
        const char * name = ggml_get_name(t);
        const bool delta = std::strcmp(name, "guide_delta") == 0;
        const bool exit = std::strcmp(name, "guide_exit") == 0;
        if (ask) return delta || exit;
        if (!delta && !exit) return true;
        const auto start = std::chrono::steady_clock::now();
        const size_t width = delta ? GuidedHead::F : GuidedHead::H;
        if (self.failed || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            t->ne[0] != int64_t(width) || t->ne[1] < 0 || t->ne[2] != 1 || t->ne[3] != 1 ||
            t->ne[1] > 4096) { self.failed = true; return false; }
        if (t->ne[1] == 0) {
            if (!self.allow_empty_outputs || !self.head.valid_round()) { self.failed = true; return false; }
            ++self.empty_prefill_calls;
            return true; // no values, no prediction/KV writes; real hook counts stay unchanged
        }
        const size_t n = width * size_t(t->ne[1]);
        std::vector<float> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n*sizeof(float));
        if (delta && self.record) { self.last_gate = tmp; self.last_guidance = self.head.guidance(); }
        if (!(delta ? self.head.delta(tmp.data(), size_t(t->ne[1]), width) : self.head.exit(tmp.data(), size_t(t->ne[1]), width))) {
            self.failed = true; return false;
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, n*sizeof(float));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
        if (delta) { ++self.delta_calls; self.delta_us += us; }
        else { ++self.exit_calls; self.exit_us += us; }
        return true;
    }
};
