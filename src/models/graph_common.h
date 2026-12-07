#pragma once

// Shared ggml graph helpers for the DiffSinger stages (channel-major [C,T] convention).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "core/backend.h"
#include "core/module_file.h"
#include "ggml-alloc.h"
#include "ggml.h"

namespace ds {

struct Config;

struct GraphCtx {
    ggml_context* ctx = nullptr;
    ModuleFile*   mod = nullptr;
    const Config* cfg = nullptr;
    std::string   prefix;
};

inline ggml_tensor* g_req(GraphCtx& c, const std::string& name, std::string* err) {
    ggml_tensor* t = c.mod->get(c.prefix + name);
    if (!t && err) *err = "missing tensor: " + c.prefix + name;
    return t;
}

inline ggml_tensor* g_linear(GraphCtx& c, const std::string& name, ggml_tensor* x,
                             std::string* err) {
    ggml_tensor* W = g_req(c, name + ".weight", err);
    if (!W) return nullptr;
    ggml_tensor* y = ggml_mul_mat(c.ctx, W, x);
    ggml_tensor* B = g_req(c, name + ".bias", err);
    if (B) y = ggml_add(c.ctx, y, B);
    return y;
}

inline ggml_tensor* g_layernorm(GraphCtx& c, ggml_tensor* x, const std::string& name,
                                float eps, std::string* err) {
    ggml_tensor* gamma = g_req(c, name + ".weight", err);
    ggml_tensor* beta  = g_req(c, name + ".bias", err);
    if (!gamma || !beta) return nullptr;
    // fused residual-free LayerNorm: norm + affine in one pass (op available on CPU & Vulkan)
    ggml_tensor* wb = ggml_concat(c.ctx, gamma, beta, 0);
    return ggml_layernorm_affine(c.ctx, x, nullptr, nullptr, wb, eps);
}
inline ggml_tensor* g_embed(GraphCtx& c, const std::string& name, ggml_tensor* ids,
                            std::string* err) {
    ggml_tensor* W = g_req(c, name, err);
    if (!W) return nullptr;
    return ggml_get_rows(c.ctx, W, ids);
}

inline ggml_tensor* g_rope(GraphCtx& c, ggml_tensor* x, ggml_tensor* pos, int head_dim,
                           float theta) {
    return ggml_rope_ext(c.ctx, x, pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 8192, theta,
                         1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

// FastSpeech2Encoder self-attention; prefix like "encoder.layers." (layer index appended).
// bias_mask (optional) additive [T,1]. x: [C,T] -> [C,T].
inline ggml_tensor* g_enc_attention(GraphCtx& c, ggml_tensor* x, ggml_tensor* pos,
                                    ggml_tensor* bias_mask, const std::string& prefix, int layer,
                                    int C, int H, float theta, std::string* err) {
    const int Dh = C / H, T = (int)x->ne[1];
    ggml_tensor* qkv = g_linear(c, prefix + std::to_string(layer) + ".op.self_attn.in_proj", x, err);
    if (!qkv) return nullptr;
    ggml_tensor* Wo = g_req(c, prefix + std::to_string(layer) + ".op.self_attn.out_proj.weight", err);
    if (!Wo) return nullptr;
    std::vector<ggml_tensor*> heads;
    heads.reserve(H);
    for (int h = 0; h < H; h++) {
        const size_t nb1 = (size_t)3 * C * sizeof(float);
        ggml_tensor* q = ggml_view_2d(c.ctx, qkv, Dh, T, nb1, (size_t)h * Dh * sizeof(float));
        ggml_tensor* k = ggml_view_2d(c.ctx, qkv, Dh, T, nb1, ((size_t)C + (size_t)h * Dh) * sizeof(float));
        ggml_tensor* v = ggml_view_2d(c.ctx, qkv, Dh, T, nb1, ((size_t)2 * C + (size_t)h * Dh) * sizeof(float));
        ggml_tensor* q3 = ggml_reshape_3d(c.ctx, ggml_cont(c.ctx, q), Dh, 1, T);
        ggml_tensor* k3 = ggml_reshape_3d(c.ctx, ggml_cont(c.ctx, k), Dh, 1, T);
        q3 = g_rope(c, q3, pos, Dh, theta);
        k3 = g_rope(c, k3, pos, Dh, theta);
        q = ggml_reshape_2d(c.ctx, q3, Dh, T);
        k = ggml_reshape_2d(c.ctx, k3, Dh, T);
        ggml_tensor* s = ggml_mul_mat(c.ctx, k, q);
        // The additive mask only holds 0 / -INF, so add-before-scaled-softmax is identical to
        // softmax(a*scale + mask): 2 ops instead of scale + add + softmax.
        if (bias_mask) s = ggml_add(c.ctx, s, bias_mask);
        s = ggml_soft_max_ext(c.ctx, s, nullptr, 1.0f / std::sqrt((float)Dh), 0.0f);
        ggml_tensor* vt = ggml_cont(c.ctx, ggml_transpose(c.ctx, v));
        heads.push_back(ggml_mul_mat(c.ctx, vt, s));
    }
    ggml_tensor* cat = heads[0];
    for (int h = 1; h < H; h++) cat = ggml_concat(c.ctx, cat, heads[h], 0);
    return ggml_mul_mat(c.ctx, Wo, cat);
}

// TransformerFFNLayer with Conv1d kernel split into taps (zero: [C,pad] or [C,1]).
inline ggml_tensor* g_enc_ffn(GraphCtx& c, ggml_tensor* x, ggml_tensor* zero,
                              const std::string& prefix, int layer, int C, int K,
                              std::string* err) {
    const int T = (int)x->ne[1], pad = K / 2;
    ggml_tensor* padded = x;
    for (int i = 0; i < pad; i++) padded = ggml_concat(c.ctx, zero, padded, 1);
    for (int i = 0; i < pad; i++) padded = ggml_concat(c.ctx, padded, zero, 1);
    ggml_tensor* acc = nullptr;
    for (int k = 0; k < K; k++) {
        ggml_tensor* W = g_req(c, prefix + std::to_string(layer) + ".op.ffn.ffn_1.tap" +
                                         std::to_string(k) + ".weight", err);
        if (!W) return nullptr;
        ggml_tensor* xs = ggml_view_2d(c.ctx, padded, C, T, (size_t)C * sizeof(float),
                                       (size_t)k * C * sizeof(float));
        ggml_tensor* y = ggml_mul_mat(c.ctx, W, xs);
        acc = acc ? ggml_add(c.ctx, acc, y) : y;
    }
    ggml_tensor* b = g_req(c, prefix + std::to_string(layer) + ".op.ffn.ffn_1.bias", err);
    if (!b) return nullptr;
    acc = ggml_add(c.ctx, acc, b);
    acc = ggml_scale(c.ctx, acc, 1.0f / std::sqrt((float)K));
    acc = ggml_gelu_erf(c.ctx, acc);
    return g_linear(c, prefix + std::to_string(layer) + ".op.ffn.ffn_2", acc, err);
}

// depthwise conv1d over k taps (zero: [C, pad])
inline ggml_tensor* g_dwconv_taps(GraphCtx& c, const std::string& name, ggml_tensor* x, int kernel,
                                  ggml_tensor* zero, std::string* err) {
    const int C = (int)x->ne[0], T = (int)x->ne[1], pad = kernel / 2;
    ggml_tensor* padded = x;
    if (pad > 0) {
        padded = ggml_concat(c.ctx, zero, padded, 1);
        padded = ggml_concat(c.ctx, padded, zero, 1);
    }
    ggml_tensor* acc = nullptr;
    for (int k = 0; k < kernel; k++) {
        ggml_tensor* W = g_req(c, name + ".t" + std::to_string(k), err);
        if (!W) return nullptr;
        ggml_tensor* xs = ggml_view_2d(c.ctx, padded, C, T, (size_t)C * sizeof(float),
                                       (size_t)k * C * sizeof(float));
        ggml_tensor* y = ggml_mul(c.ctx, xs, W);
        acc = acc ? ggml_add(c.ctx, acc, y) : y;
    }
    ggml_tensor* b = g_req(c, name + ".bias", err);
    if (!b) return nullptr;
    return ggml_add(c.ctx, acc, b);
}

// dense conv1d over k taps via matmuls (zero: [C, pad]); exact F32
inline ggml_tensor* g_conv1d_taps(GraphCtx& c, const std::string& name, ggml_tensor* x, int pad,
                                  ggml_tensor* zero, std::string* err) {
    const int C = (int)x->ne[0], T = (int)x->ne[1];
    ggml_tensor* B = g_req(c, name + ".bias", err);
    if (!B) return nullptr;
    const int K = 2 * pad + 1;
    ggml_tensor* padded = x;
    if (pad > 0) {
        padded = ggml_concat(c.ctx, zero, padded, 1);
        padded = ggml_concat(c.ctx, padded, zero, 1);
    }
    ggml_tensor* acc = nullptr;
    for (int k = 0; k < K; k++) {
        ggml_tensor* W = g_req(c, name + ".tap" + std::to_string(k) + ".weight", err);
        if (!W) return nullptr;
        ggml_tensor* xs = ggml_view_2d(c.ctx, padded, C, T, (size_t)C * sizeof(float),
                                       (size_t)k * C * sizeof(float));
        ggml_tensor* y = ggml_mul_mat(c.ctx, W, xs);
        acc = acc ? ggml_add(c.ctx, acc, y) : y;
    }
    return ggml_add(c.ctx, acc, B);
}

using GraphFeeds = std::vector<std::pair<ggml_tensor*, std::pair<const void*, size_t>>>;

// build graph from `out`, allocate, upload feeds, compute, read `out` into dst.
inline bool g_run_graph(Backend* be, ggml_context* ctx, ggml_tensor* out, std::vector<float>* dst,
                        const GraphFeeds& feeds, const char* what, std::string* err,
                        const std::vector<std::pair<std::string, ggml_tensor*>>* dumps = nullptr,
                        const char* dump_dir = nullptr) {
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32768, false);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(be->buft());
    if (!ggml_gallocr_alloc_graph(ga, gf)) {
        if (err) *err = std::string("gallocr alloc failed (") + what + ")";
        ggml_gallocr_free(ga);
        return false;
    }
    for (auto& f : feeds) ggml_backend_tensor_set(f.first, f.second.first, 0, f.second.second);
    ggml_status st = ggml_backend_graph_compute(be->handle(), gf);
    if (st != GGML_STATUS_SUCCESS) {
        if (err) *err = std::string(what) + " compute failed: " + ggml_status_to_string(st);
        ggml_gallocr_free(ga);
        return false;
    }
    dst->assign((size_t)ggml_nelements(out), 0.0f);
    ggml_backend_tensor_get(out, dst->data(), 0, dst->size() * sizeof(float));
    if (dumps && dump_dir) {
        for (auto& d : *dumps) {
            std::vector<float> buf((size_t)ggml_nelements(d.second));
            ggml_backend_tensor_get(d.second, buf.data(), 0, buf.size() * sizeof(float));
            std::string path = std::string(dump_dir) + "/" + d.first + ".f32";
            FILE* fp = std::fopen(path.c_str(), "wb");
            if (fp) { std::fwrite(buf.data(), sizeof(float), buf.size(), fp); std::fclose(fp); }
        }
    }
    ggml_gallocr_free(ga);
    return true;
}

// LengthRegulator: frame -> 1-based token index; 0 for frames beyond the sum.
inline void g_mel2x(const std::vector<int32_t>& dur, int T, std::vector<int32_t>* map) {
    map->assign(T, 0);
    int t = 0;
    for (size_t i = 0; i < dur.size() && t < T; i++) {
        for (int k = 0; k < dur[i] && t < T; k++) (*map)[t++] = (int32_t)i + 1;
    }
}

} // namespace ds



