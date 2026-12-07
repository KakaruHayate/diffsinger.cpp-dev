#include "models/lynxnet2.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/log.h"
#include "ggml-alloc.h"

namespace ds {
namespace {

constexpr float LN_EPS = 1e-5f;

ggml_tensor* req(ModuleFile* mod, const std::string& name, std::string* err) {
    ggml_tensor* t = mod->get(name);
    if (!t && err) *err = "missing tensor: " + name;
    return t;
}

void maybe_f32(ggml_tensor* y) {
    // Optional strict-F32 matmul path (DS_VK_F32_MM): useful to isolate Vulkan f16
    // downcasting/accumulation from other precision sources. No effect on CPU output.
    static const bool on = getenv("DS_VK_F32_MM") != nullptr;
    if (!on) return;
    ggml_prec_set_acc(y, GGML_PREC_F32);
    ggml_prec_set_src(y, GGML_PREC_F32, 0);
    ggml_prec_set_src(y, GGML_PREC_F32, 1);
}

ggml_tensor* linear(ggml_context* ctx, ModuleFile* mod, const std::string& w,
                    const std::string& b, ggml_tensor* x, std::string* err) {
    ggml_tensor* W = req(mod, w, err);
    if (!W) return nullptr;
    // DS_VK_F16_ACT: cast activations to f16 when the weight is f16, so Vulkan can use the
    // coopmat/tensor-core path (f32 accumulate). Keeps everything else in f32.
    static const bool f16_act = getenv("DS_VK_F16_ACT") != nullptr;
    ggml_tensor* xm = x;
    if (f16_act && W->type == GGML_TYPE_F16) xm = ggml_cast(ctx, x, GGML_TYPE_F16);
    ggml_tensor* y = ggml_mul_mat(ctx, W, xm);
    maybe_f32(y);
    if (!b.empty()) {
        ggml_tensor* B = req(mod, b, err);
        if (!B) return nullptr;
        y = ggml_add(ctx, y, B);
    }
    return y;
}

ggml_tensor* layernorm(ggml_context* ctx, ModuleFile* mod, ggml_tensor* x, const std::string& w,
                       const std::string& b, std::string* err) {
    ggml_tensor* gamma = req(mod, w, err);
    ggml_tensor* beta  = req(mod, b, err);
    if (!gamma || !beta) return nullptr;
    // fused residual-free LayerNorm + affine in one pass
    ggml_tensor* wb = ggml_concat(ctx, gamma, beta, 0);
    return ggml_layernorm_affine(ctx, x, nullptr, nullptr, wb, LN_EPS);
}

// depthwise conv1d through per-tap broadcast multiplies on shifted views
ggml_tensor* dwconv(ggml_context* ctx, ModuleFile* mod, const std::string& prefix, int layer,
                    ggml_tensor* x, const LynxNet2Config& cfg, ggml_tensor* zero_pad,
                    std::string* err) {
    const int C   = cfg.num_channels;
    const int T   = (int)x->ne[1];
    const int pad = cfg.kernel / 2;

    ggml_tensor* padded = x;
    if (pad > 0) {
        padded = ggml_concat(ctx, zero_pad, padded, 1);
        padded = ggml_concat(ctx, padded, zero_pad, 1);
    }
    ggml_tensor* acc = nullptr;
    for (int k = 0; k < cfg.kernel; k++) {
        ggml_tensor* w = req(mod, prefix + ".residual_layers." + std::to_string(layer) +
                                      ".net.2.t" + std::to_string(k), err);
        if (!w) return nullptr;
        ggml_tensor* xs = ggml_view_2d(ctx, padded, C, T, (size_t)C * sizeof(float),
                                       (size_t)k * C * sizeof(float));
        ggml_tensor* y = ggml_mul(ctx, xs, w);
        acc = acc ? ggml_add(ctx, acc, y) : y;
    }
    ggml_tensor* bias = req(mod, prefix + ".residual_layers." + std::to_string(layer) +
                                   ".net.2.bias", err);
    if (!bias) return nullptr;
    return ggml_add(ctx, acc, bias);
}

ggml_tensor* glu(ggml_context* ctx, ggml_tensor* z, int inner, bool softsign, ggml_tensor* ones) {
    const int T = (int)z->ne[1];
    const size_t nb1 = (size_t)2 * inner * sizeof(float);
    ggml_tensor* out  = ggml_view_2d(ctx, z, inner, T, nb1, 0);
    ggml_tensor* gate = ggml_view_2d(ctx, z, inner, T, nb1, (size_t)inner * sizeof(float));
    if (softsign) {
        ggml_tensor* den = ggml_add(ctx, ggml_abs(ctx, gate), ones);  // 1 + |gate|
        gate = ggml_div(ctx, gate, den);
    } else {
        gate = ggml_silu(ctx, gate);
    }
    return ggml_mul(ctx, out, gate);
}

std::vector<float> sinusoidal_step_embedding(float step, int channels) {
    const int half = channels / 2;
    const float denom = (float)(half - 1);
    const float scale = std::log(10000.0f) / denom;
    std::vector<float> e((size_t)channels, 0.0f);
    for (int i = 0; i < half; i++) {
        const float f = std::exp(-(float)i * scale);
        const float v = step * f;
        e[(size_t)i]        = std::sin(v);
        e[(size_t)half + i] = std::cos(v);
    }
    return e;
}

} // namespace

bool LynxNet2::load(ModuleFile* mod, const std::string& prefix, const LynxNet2Config& cfg,
                    Backend* be, std::string* err) {
    mod_    = mod;
    cfg_    = cfg;
    prefix_ = prefix;
    be_     = be;
    // sanity: first layer tensors must exist
    if (!req(mod, prefix + ".input_projection.weight", err)) return false;
    if (!req(mod, prefix + ".conditioner_projection.weight", err)) return false;
    return true;
}

bool LynxNet2::build(int T, std::string* err) {
    release();
    const int C   = cfg_.num_channels;
    const int IN  = cfg_.in_dims * cfg_.n_feats;
    const int inner = C * cfg_.expansion;
    const bool softsign = cfg_.glu != "swiglu";

    ggml_init_params ip = { 256ull * 1024 * 1024, nullptr, true };
    ctx_ = ggml_init(ip);
    if (!ctx_) { if (err) *err = "ggml_init failed"; return false; }
    ggml_context* ctx = ctx_;

    auto input_f32_2 = [&](const char* name, int n0, int n1) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };

    t_spec_ = input_f32_2("spec", IN, T);
    t_cond_ = input_f32_2("cond", cfg_.hidden, T);
    t_step_ = input_f32_2("step_emb", C, 1);
    const char* dump_dir = getenv("DS_LYNX2_DUMP");
    dump_dir_ = dump_dir ? dump_dir : "";
    dumps_.clear();
    auto dump = [&](const char* nm, ggml_tensor* t) {
        if (!dump_dir) return;
        ggml_set_name(t, nm);
        ggml_set_output(t);
        dumps_.emplace_back(nm, t);
    };
    if (cfg_.num_layers > 0) {
        t_ones_ = input_f32_2("ones", 1, 1);
        // The fused F32-im2col depthwise conv does its own padding, so the zero_pad input is
        // only created for the per-tap fallback (an unused graph input would get no buffer).
        t_zero_ = input_f32_2("zero_pad", C, cfg_.kernel / 2);
    }

    ggml_tensor* x = linear(ctx, mod_, prefix_ + ".input_projection.weight",
                            prefix_ + ".input_projection.bias", t_spec_, err);
    if (!x) { release(); return false; }
    dump("x_inproj", x);
    {
        ggml_tensor* W = req(mod_, prefix_ + ".conditioner_projection.weight", err);
        ggml_tensor* B = req(mod_, prefix_ + ".conditioner_projection.bias", err);
        if (!W || !B) { release(); return false; }
        ggml_tensor* cp;
        if (cfg_.conditioner_cache) {
            ggml_tensor* W2 = ggml_reshape_2d(ctx, W, cfg_.hidden, C);
            ggml_tensor* cond_m = t_cond_;
            if (getenv("DS_VK_F16_ACT") && W->type == GGML_TYPE_F16)
                cond_m = ggml_cast(ctx, t_cond_, GGML_TYPE_F16);
            cp = ggml_mul_mat(ctx, W2, cond_m);
            maybe_f32(cp);
        } else {
            cp = ggml_mul_mat(ctx, W, t_cond_);
            maybe_f32(cp);
        }
        cp = ggml_add(ctx, cp, B);
        x = ggml_add(ctx, x, cp);
        dump("x_cond", x);
    }
    {
        ggml_tensor* s = linear(ctx, mod_, prefix_ + ".diffusion_embedding.1.weight",
                                prefix_ + ".diffusion_embedding.1.bias", t_step_, err);
        if (!s) { release(); return false; }
        s = ggml_gelu_erf(ctx, s);
        s = linear(ctx, mod_, prefix_ + ".diffusion_embedding.3.weight",
                   prefix_ + ".diffusion_embedding.3.bias", s, err);
        if (!s) { release(); return false; }
        x = ggml_add(ctx, x, s);
        dump("x_step", x);
    }
    for (int l = 0; l < cfg_.num_layers; l++) {
        const std::string p = prefix_ + ".residual_layers." + std::to_string(l) + ".net";
        ggml_tensor* h = x;
        ggml_tensor* n = layernorm(ctx, mod_, x, p + ".0.weight", p + ".0.bias", err);
        if (!n) { release(); return false; }
        ggml_tensor* d = dwconv(ctx, mod_, prefix_, l, n, cfg_, t_zero_, err);
        if (!d) { release(); return false; }
        if (dump_dir && l == 0) dump("b0_dw", d);
        ggml_tensor* y = linear(ctx, mod_, p + ".4.weight", p + ".4.bias", d, err);
        if (!y) { release(); return false; }
        if (dump_dir && l == 0) dump("b0_y4", y);
        y = glu(ctx, y, inner, softsign, t_ones_);
        if (dump_dir && l == 0) dump("b0_glu1", y);
        y = linear(ctx, mod_, p + ".6.weight", p + ".6.bias", y, err);
        if (!y) { release(); return false; }
        if (dump_dir && l == 0) dump("b0_y6", y);
        y = glu(ctx, y, inner, softsign, t_ones_);
        if (dump_dir && l == 0) dump("b0_glu2", y);
        y = linear(ctx, mod_, p + ".8.weight", p + ".8.bias", y, err);
        if (!y) { release(); return false; }
        if (dump_dir && l == 0) dump("b0_y8", y);
        x = ggml_add(ctx, h, y);
        if (dump_dir) {
            char nm[32]; std::snprintf(nm, sizeof nm, "block%d", l);
            dump(nm, x);
        }
    }
    x = layernorm(ctx, mod_, x, prefix_ + ".norm.weight", prefix_ + ".norm.bias", err);
    if (!x) { release(); return false; }
    dump("x_norm", x);
    x = linear(ctx, mod_, prefix_ + ".output_projection.weight",
               prefix_ + ".output_projection.bias", x, err);
    if (!x) { release(); return false; }
    ggml_set_name(x, "out");
    ggml_set_output(x);
    t_out_ = x;

    graph_ = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(graph_, t_out_);
    galloc_ = ggml_gallocr_new(be_->buft());
    if (!ggml_gallocr_alloc_graph(galloc_, graph_)) {
        if (err) *err = "gallocr alloc failed";
        release();
        return false;
    }
    built_T_ = T;
    return true;
}

void LynxNet2::release() {
    if (galloc_) { ggml_gallocr_free(galloc_); galloc_ = nullptr; }
    if (ctx_) { ggml_free(ctx_); ctx_ = nullptr; }
    graph_ = nullptr;
    t_spec_ = t_cond_ = t_step_ = t_ones_ = t_zero_ = t_out_ = nullptr;
    dumps_.clear();
    built_T_ = -1;
}

LynxNet2::~LynxNet2() { release(); }

bool LynxNet2::run(const std::vector<float>& spec, const std::vector<float>& cond, float step,
                   int T, std::vector<float>* out, std::string* err) {
    const int C  = cfg_.num_channels;
    const int IN = cfg_.in_dims * cfg_.n_feats;
    if (built_T_ != T) {
        if (!build(T, err)) return false;
    }
    ggml_backend_tensor_set(t_spec_, spec.data(), 0, (size_t)IN * T * sizeof(float));
    ggml_backend_tensor_set(t_cond_, cond.data(), 0, (size_t)cfg_.hidden * T * sizeof(float));
    std::vector<float> se = sinusoidal_step_embedding(step, C);
    ggml_backend_tensor_set(t_step_, se.data(), 0, (size_t)C * sizeof(float));
    const float one = 1.0f;
    if (t_ones_) ggml_backend_tensor_set(t_ones_, &one, 0, sizeof(float));
    if (t_zero_) {
        std::vector<float> zeros((size_t)C * (cfg_.kernel / 2), 0.0f);
        ggml_backend_tensor_set(t_zero_, zeros.data(), 0, zeros.size() * sizeof(float));
    }
    ggml_status st = ggml_backend_graph_compute(be_->handle(), graph_);
    if (st != GGML_STATUS_SUCCESS) {
        if (err) *err = std::string("graph compute failed: ") + ggml_status_to_string(st);
        return false;
    }
    out->assign((size_t)IN * T, 0.0f);
    ggml_backend_tensor_get(t_out_, out->data(), 0, out->size() * sizeof(float));
    if (!dumps_.empty() && !dump_dir_.empty()) {
        for (auto& d : dumps_) {
            std::vector<float> buf((size_t)ggml_nelements(d.second));
            ggml_backend_tensor_get(d.second, buf.data(), 0, buf.size() * sizeof(float));
            std::string path = dump_dir_ + "/" + d.first + ".f32";
            FILE* fp = std::fopen(path.c_str(), "wb");
            if (fp) { std::fwrite(buf.data(), sizeof(float), buf.size(), fp); std::fclose(fp); }
        }
    }
    return true;
}

} // namespace ds



