#pragma once

#include <string>
#include <utility>
#include <vector>

#include "core/backend.h"
#include "core/module_file.h"

namespace ds {

// LYNXNet2 denoiser backbone (modules/backbones/lynxnet2.py).
struct LynxNet2Config {
    int in_dims          = 128;   // M (repeat bins / mel bins)
    int n_feats          = 1;     // F
    int num_channels     = 1024;
    int num_layers       = 6;
    int kernel           = 31;
    int expansion        = 1;
    int hidden           = 384;   // conditioner channels
    bool conditioner_cache = true;
    std::string glu      = "softsign";  // softsign | swiglu
};

class LynxNet2 {
public:
    LynxNet2() = default;
    ~LynxNet2();
    LynxNet2(const LynxNet2&) = delete;
    LynxNet2& operator=(const LynxNet2&) = delete;

    bool load(ModuleFile* mod, const std::string& prefix, const LynxNet2Config& cfg, Backend* be,
              std::string* err);
    // spec: [in_dims * n_feats, T] channel-major, cond: [hidden, T], step scalar.
    // out:  [in_dims * n_feats, T] channel-major.
    bool run(const std::vector<float>& spec, const std::vector<float>& cond, float step, int T,
             std::vector<float>* out, std::string* err);

    const LynxNet2Config& config() const { return cfg_; }

private:
    bool build(int T, std::string* err);
    void release();

    LynxNet2Config cfg_;
    std::string   prefix_;
    ModuleFile*   mod_ = nullptr;
    Backend*      be_  = nullptr;

    // cached graph for a fixed T (diffusion stages call run() once per sampling step)
    int            built_T_ = -1;
    ggml_context*  ctx_     = nullptr;
    ggml_cgraph*   graph_   = nullptr;
    ggml_gallocr_t galloc_  = nullptr;
    ggml_tensor*   t_spec_  = nullptr;
    ggml_tensor*   t_cond_  = nullptr;
    ggml_tensor*   t_step_  = nullptr;
    ggml_tensor*   t_ones_  = nullptr;
    ggml_tensor*   t_zero_  = nullptr;
    ggml_tensor*   t_out_   = nullptr;
    std::string    dump_dir_;
    std::vector<std::pair<std::string, ggml_tensor*>> dumps_;
};

} // namespace ds

