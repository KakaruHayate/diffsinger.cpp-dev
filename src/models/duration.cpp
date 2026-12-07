#include "models/duration.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/log.h"
#include "ggml-alloc.h"

namespace ds {
namespace {

constexpr float LN_EPS_ENCODER = 1e-12f;
constexpr float LN_EPS_DEFAULT = 1e-5f;
constexpr int   GRAPH_SIZE     = 8192;

struct Builder {
    ggml_context* ctx = nullptr;
    const Config* cfg = nullptr;
    ModuleFile*   ling = nullptr;
    ModuleFile*   dur = nullptr;
    std::vector<ggml_tensor*> extra_inputs;  // filled by caller
    const char* dump_dir = nullptr;
    std::vector<std::pair<std::string, ggml_tensor*>>* dumps = nullptr;
};

// ---- small helpers --------------------------------------------------------

ggml_tensor* find_tensor(Builder& b, const char* name) {
    if (auto* t = b.ling->get(name)) return t;
    if (auto* t = b.dur->get(name)) return t;
    // dynamic graph inputs
    for (auto* t : b.extra_inputs) {
        if (t->name && std::strcmp(t->name, name) == 0) return t;
    }
    return nullptr;
}

ggml_tensor* req(Builder& b, const std::string& name, std::string* err) {
    ggml_tensor* t = find_tensor(b, name.c_str());
    if (!t && err) *err = "missing tensor: " + name;
    return t;
}

ggml_tensor* linear(Builder& b, const std::string& w, const std::string& bias, ggml_tensor* x,
                    std::string* err, bool has_bias = true) {
    ggml_tensor* W = req(b, w, err);
    if (!W) return nullptr;
    ggml_tensor* y = ggml_mul_mat(b.ctx, W, x);
    if (has_bias) {
        ggml_tensor* B = req(b, bias, err);
        if (!B) return nullptr;
        y = ggml_add(b.ctx, y, B);
    }
    return y;
}

ggml_tensor* layer_norm(Builder& b, ggml_tensor* x, const std::string& w, const std::string& bias,
                        float eps, std::string* err) {
    ggml_tensor* gamma = req(b, w, err);
    ggml_tensor* beta  = req(b, bias, err);
    if (!gamma || !beta) return nullptr;
    ggml_tensor* n = ggml_norm(b.ctx, x, eps);
    n = ggml_mul(b.ctx, n, gamma);
    n = ggml_add(b.ctx, n, beta);
    return n;
}

ggml_tensor* embed(Builder& b, const std::string& w, ggml_tensor* ids, std::string* err) {
    ggml_tensor* W = req(b, w, err);
    if (!W) return nullptr;
    return ggml_get_rows(b.ctx, W, ids);
}

ggml_tensor* rope(Builder& b, ggml_tensor* x, ggml_tensor* pos, int head_dim) {
    const int n_dims = head_dim;
    return ggml_rope_ext(b.ctx, x, pos, nullptr, n_dims, GGML_ROPE_TYPE_NEOX, 8192,
                         b.cfg->rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

// Multi-head self-attention for the FastSpeech2 encoder (pre-LN done by caller).
// x: [C, T]; returns [C, T]. bias_mask (optional): additive [T,1] over keys.
ggml_tensor* enc_attention(Builder& b, ggml_tensor* x, ggml_tensor* pos, ggml_tensor* bias_mask,
                           const std::string& layer_prefix, int layer, std::string* err) {
    const int C  = b.cfg->hidden_size;
    const int H  = b.cfg->num_heads;
    const int Dh = C / H;
    const int T  = (int)x->ne[1];

    ggml_tensor* Wqkv = req(b, layer_prefix + std::to_string(layer) + ".op.self_attn.in_proj.weight", err);
    if (!Wqkv) return nullptr;
    ggml_tensor* Wo = req(b, layer_prefix + std::to_string(layer) + ".op.self_attn.out_proj.weight", err);
    if (!Wo) return nullptr;

    ggml_tensor* qkv = ggml_mul_mat(b.ctx, Wqkv, x);  // [3C, T]
    if (b.dump_dir && layer == 0) {
        ggml_set_name(qkv, "l0_qkv");
        ggml_set_output(qkv);
        b.dumps->emplace_back("l0_qkv", qkv);
    }
    std::vector<ggml_tensor*> heads;
    heads.reserve(H);
    for (int h = 0; h < H; h++) {
        const size_t off_q = (size_t)h * Dh * sizeof(float);
        const size_t off_k = ((size_t)C + (size_t)h * Dh) * sizeof(float);
        const size_t off_v = ((size_t)2 * C + (size_t)h * Dh) * sizeof(float);
        const size_t nb1   = (size_t)3 * C * sizeof(float);
        ggml_tensor* q = ggml_view_2d(b.ctx, qkv, Dh, T, nb1, off_q);
        ggml_tensor* k = ggml_view_2d(b.ctx, qkv, Dh, T, nb1, off_k);
        ggml_tensor* v = ggml_view_2d(b.ctx, qkv, Dh, T, nb1, off_v);
        if (pos) {
            // ggml rope wants a 3-D tensor [head_dim, 1, tokens] with positions [tokens]
            ggml_tensor* q3 = ggml_reshape_3d(b.ctx, ggml_cont(b.ctx, q), Dh, 1, T);
            ggml_tensor* k3 = ggml_reshape_3d(b.ctx, ggml_cont(b.ctx, k), Dh, 1, T);
            q3 = rope(b, q3, pos, Dh);
            k3 = rope(b, k3, pos, Dh);
            q = ggml_reshape_2d(b.ctx, q3, Dh, T);
            k = ggml_reshape_2d(b.ctx, k3, Dh, T);
        }
        ggml_tensor* s = ggml_mul_mat(b.ctx, k, q);  // [T, T]
        s = ggml_scale(b.ctx, s, 1.0f / std::sqrt((float)Dh));
        if (bias_mask) s = ggml_add(b.ctx, s, bias_mask);
        s = ggml_soft_max(b.ctx, s);
        // ctx = attn^T V -> mul_mat needs V transposed to [T, Dh]
        ggml_tensor* vt = ggml_cont(b.ctx, ggml_transpose(b.ctx, v));
        ggml_tensor* ctxh = ggml_mul_mat(b.ctx, vt, s);  // [Dh, T]
        heads.push_back(ctxh);
    }
    ggml_tensor* cat = heads[0];
    for (int h = 1; h < H; h++) cat = ggml_concat(b.ctx, cat, heads[h], 0);
    return ggml_mul_mat(b.ctx, Wo, cat);
}

// TransformerFFNLayer: Linear-free: Conv1d(C, 4C, k) split into taps, scale, GELU, Linear(4C, C).
ggml_tensor* enc_ffn(Builder& b, ggml_tensor* x, const std::string& layer_prefix, int layer,
                     std::string* err) {
    const int C  = b.cfg->hidden_size;
    const int K  = b.cfg->enc_ffn_kernel;
    const int OC = 4 * C;
    const int T  = (int)x->ne[1];
    const int pad = K / 2;

    ggml_tensor* zero = ggml_new_tensor_2d(b.ctx, GGML_TYPE_F32, C, 1);
    ggml_set_name(zero, "zero_pad");
    ggml_set_input(zero);
    b.extra_inputs.push_back(zero);

    ggml_tensor* padded = x;
    for (int i = 0; i < pad; i++) padded = ggml_concat(b.ctx, zero, padded, 1);
    for (int i = 0; i < pad; i++) padded = ggml_concat(b.ctx, padded, zero, 1);

    ggml_tensor* acc = nullptr;
    for (int k = 0; k < K; k++) {
        ggml_tensor* Wk = req(b, layer_prefix + std::to_string(layer) + ".op.ffn.ffn_1.tap" +
                                     std::to_string(k) + ".weight", err);
        if (!Wk) return nullptr;
        ggml_tensor* xs = ggml_view_2d(b.ctx, padded, C, T, (size_t)C * sizeof(float),
                                       (size_t)k * C * sizeof(float));
        ggml_tensor* y = ggml_mul_mat(b.ctx, Wk, xs);
        acc = acc ? ggml_add(b.ctx, acc, y) : y;
    }
    ggml_tensor* bias = req(b, layer_prefix + std::to_string(layer) + ".op.ffn.ffn_1.bias", err);
    if (!bias) return nullptr;
    acc = ggml_add(b.ctx, acc, bias);
    acc = ggml_scale(b.ctx, acc, 1.0f / std::sqrt((float)K));
    acc = ggml_gelu_erf(b.ctx, acc);
    return linear(b, layer_prefix + std::to_string(layer) + ".op.ffn.ffn_2.weight",
                  layer_prefix + std::to_string(layer) + ".op.ffn.ffn_2.bias", acc, err);
}

} // namespace

// ---------------------------------------------------------------------------

bool DurationStage::load(const std::string& model_dir, Backend* backend, const Config& cfg,
                         std::string* err) {
    backend_ = backend;
    cfg_     = cfg;

    auto ling = ModuleFile::load(model_dir + "/linguistic.dur.gguf", backend->handle(), backend->buft(), err);
    if (!ling) return false;
    auto dur = ModuleFile::load(model_dir + "/dur.gguf", backend->handle(), backend->buft(), err);
    if (!dur) return false;
    ling_ = std::move(ling);
    dur_  = std::move(dur);

    // small constants kept on host: per-block relative bias [heads * window]
    const int win = 2 * cfg_.dur_radius + 1;
    rel_bias_.assign(cfg_.dur_blocks, std::vector<float>((size_t)cfg_.dur_heads * win, 0.0f));
    for (int blk = 0; blk < cfg_.dur_blocks; blk++) {
        ggml_tensor* rb = dur_->get("dur_predictor.blocks." + std::to_string(blk) + ".attn.relative_bias");
        if (!rb) {
            if (err) *err = "missing dur relative_bias (block " + std::to_string(blk) + ")";
            return false;
        }
        if ((int)ggml_nelements(rb) != cfg_.dur_heads * win) {
            if (err) *err = "relative_bias size mismatch";
            return false;
        }
        ggml_backend_tensor_get(rb, rel_bias_[blk].data(), 0,
                                (size_t)cfg_.dur_heads * win * sizeof(float));
    }
    return true;
}

bool DurationStage::run(const DurationInputs& in, DurationOutputs* out, std::string* err) {
    const int T = (int)in.tokens.size();
    const int W = (int)in.word_div.size();
    if (T <= 0 || W <= 0) {
        if (err) *err = "empty input";
        return false;
    }
    const int C = cfg_.hidden_size;

    // ---- host-side preprocessing -----------------------------------------
    std::vector<int32_t> ph2word(T, 0);
    {
        int t = 0;
        for (int w = 0; w < W && t < T; w++) {
            const int n = in.word_div[w];
            for (int i = 0; i < n && t < T; i++) ph2word[t++] = w + 1;
        }
        for (; t < T; t++) ph2word[t] = W;  // defensive
    }
    std::vector<int32_t> onset(T, 0);
    for (int t = 0; t < T; t++) {
        onset[t] = (t == 0 || ph2word[t] != ph2word[t - 1]) ? 1 : 0;
    }
    std::vector<float> word_dur_tok(T, 0.0f);
    std::vector<int32_t> pos_fwd(T, 0), pos_rev(T, 0);
    {
        std::vector<int> first(T, 0), last(T, 0);
        // word sizes
        std::vector<int> wsize(W, 0);
        for (int t = 0; t < T; t++) wsize[ph2word[t] - 1]++;
        std::vector<int> seen(W, 0);
        for (int t = 0; t < T; t++) {
            const int w = ph2word[t] - 1;
            pos_fwd[t] = std::min(seen[w], cfg_.dur_radius);
            pos_rev[t] = std::min(wsize[w] - 1 - seen[w], cfg_.dur_radius);
            seen[w]++;
            word_dur_tok[t] = (float)in.word_dur[w];
        }
    }
    std::vector<float> nonpad(T, 0.0f);
    for (int t = 0; t < T; t++) nonpad[t] = in.tokens[t] != 0 ? 1.0f : 0.0f;

    std::vector<int32_t> lang_ids(T, 0);
    if (cfg_.use_lang_id && !in.languages.empty() && !cfg_.cross_lingual_token_idx.empty()) {
        for (int t = 0; t < T; t++) {
            bool cross = false;
            for (int idx : cfg_.cross_lingual_token_idx) {
                if (in.tokens[t] == idx) { cross = true; break; }
            }
            lang_ids[t] = cross ? in.languages[t] : 0;
        }
    }

    // fs2 key mask: 0 for valid, -inf for padded keys
    std::vector<float> key_mask(T, 0.0f);
    for (int t = 0; t < T; t++) if (in.tokens[t] == 0) key_mask[t] = -INFINITY;

    // duration-predictor bias: per block, per head [T,T]
    const int win = 2 * cfg_.dur_radius + 1;
    std::vector<std::vector<float>> dbias_blocks(cfg_.dur_blocks);
    for (int blk = 0; blk < cfg_.dur_blocks; blk++) {
        auto& db = dbias_blocks[blk];
        db.assign((size_t)cfg_.dur_heads * T * T, 0.0f);
        for (int h = 0; h < cfg_.dur_heads; h++) {
            const float* rb = rel_bias_[blk].data() + (size_t)h * win;
            float* dst = db.data() + (size_t)h * T * T;
            for (int q = 0; q < T; q++) {
                for (int k = 0; k < T; k++) {
                    const int off = k - q + cfg_.dur_radius;
                    float v = (off >= 0 && off < win) ? rb[off] : -1e4f;
                    if (in.tokens[k] == 0) v = -1e4f;
                    dst[(size_t)q * T + k] = v;
                }
            }
        }
    }

    // ---- graph ------------------------------------------------------------
    ggml_init_params ip = { 256ull * 1024 * 1024, nullptr, /*no_alloc*/ true };
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) { if (err) *err = "ggml_init failed"; return false; }

    Builder b;
    b.ctx = ctx; b.cfg = &cfg_; b.ling = ling_.get(); b.dur = dur_.get();
    const char* dump_dir = getenv("DS_DUMP_STAGES");
    std::vector<std::pair<std::string, ggml_tensor*>> dumps;
    b.dump_dir = dump_dir;
    b.dumps = &dumps;

    auto new_input_i32 = [&](const char* name, int n) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        ggml_set_name(t, name);
        ggml_set_input(t);
        b.extra_inputs.push_back(t);
        return t;
    };
    auto new_input_f32_1 = [&](const char* name, int n) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_name(t, name);
        ggml_set_input(t);
        b.extra_inputs.push_back(t);
        return t;
    };
    auto new_input_f32_2 = [&](const char* name, int n0, int n1) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        ggml_set_input(t);
        b.extra_inputs.push_back(t);
        return t;
    };

    ggml_tensor* i_tokens = new_input_i32("tokens", T);
    ggml_tensor* i_lang   = new_input_i32("languages", T);
    ggml_tensor* i_onset  = new_input_i32("onset", T);
    ggml_tensor* i_worddur= new_input_f32_1("word_dur_tok", T);
    ggml_tensor* i_midi   = new_input_i32("ph_midi", T);
    ggml_tensor* i_posf   = new_input_i32("pos_fwd", T);
    ggml_tensor* i_posr   = new_input_i32("pos_rev", T);
    ggml_tensor* i_tokpos = new_input_i32("token_pos", T);
    ggml_tensor* i_nonpad = new_input_f32_2("nonpad", 1, T);
    ggml_tensor* i_keymask= new_input_f32_2("key_mask", T, 1);
    ggml_tensor* i_spk    = new_input_f32_1("spk_embed", C);
    std::vector<ggml_tensor*> i_dbias(cfg_.dur_blocks, nullptr);
    for (int blk = 0; blk < cfg_.dur_blocks; blk++) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "dur_bias_%d", blk);
        i_dbias[blk] = new_input_f32_2(nm, T, cfg_.dur_heads * T);
    }

    // rename tensors for lookup
    ggml_set_name(i_posf, "pos_fwd");

    // ---- linguistic encoder ----
    ggml_tensor* x = embed(b, "txt_embed.weight", i_tokens, err);
    if (!x) { ggml_free(ctx); return false; }
    x = ggml_scale(b.ctx, x, std::sqrt((float)C));
    ggml_tensor* extra = embed(b, "onset_embed.weight", i_onset, err);
    if (!extra) { ggml_free(ctx); return false; }
    {
        // word_dur_embed: AdamWLinear(1, C) applied to [1, T]
        ggml_tensor* wd = ggml_reshape_2d(b.ctx, i_worddur, 1, T);
        ggml_tensor* wde = linear(b, "word_dur_embed.weight", "word_dur_embed.bias", wd, err);
        if (!wde) { ggml_free(ctx); return false; }
        extra = ggml_add(b.ctx, extra, wde);
    }
    if (cfg_.use_lang_id) {
        ggml_tensor* le = embed(b, "lang_embed.weight", i_lang, err);
        if (!le) { ggml_free(ctx); return false; }
        extra = ggml_add(b.ctx, extra, le);
    }
    x = ggml_add(b.ctx, x, extra);
    auto dump_tensor = [&](const char* name, ggml_tensor* t) {
        if (!dump_dir) return;
        ggml_set_name(t, name);
        ggml_set_output(t);
        dumps.emplace_back(name, t);
    };
    dump_tensor("emb", x);

    for (int l = 0; l < cfg_.enc_layers; l++) {
        const std::string lp = "encoder.layers." + std::to_string(l);
        ggml_tensor* h = x;
        ggml_tensor* n = layer_norm(b, x, lp + ".op.layer_norm1.weight", lp + ".op.layer_norm1.bias",
                                    LN_EPS_ENCODER, err);
        if (!n) { ggml_free(ctx); return false; }
        if (dump_dir && l == 0) {
            char nm[32]; std::snprintf(nm, sizeof nm, "l0_norm1");
            dump_tensor(nm, n);
        }
        ggml_tensor* a = enc_attention(b, n, i_tokpos, i_keymask, "encoder.layers.", l, err);
        if (!a) { ggml_free(ctx); return false; }
        if (dump_dir) {
            char nm[32]; std::snprintf(nm, sizeof nm, "l%d_attn", l);
            dump_tensor(nm, a);
        }
        x = ggml_add(b.ctx, h, a);
        x = ggml_mul(b.ctx, x, i_nonpad);
        h = x;
        n = layer_norm(b, x, lp + ".op.layer_norm2.weight", lp + ".op.layer_norm2.bias",
                       LN_EPS_ENCODER, err);
        if (!n) { ggml_free(ctx); return false; }
        ggml_tensor* f = enc_ffn(b, n, "encoder.layers.", l, err);
        if (!f) { ggml_free(ctx); return false; }
        if (dump_dir) {
            char nm[32]; std::snprintf(nm, sizeof nm, "l%d_ffn", l);
            dump_tensor(nm, f);
        }
        x = ggml_add(b.ctx, h, f);
        x = ggml_mul(b.ctx, x, i_nonpad);
        if (dump_dir) {
            char nm[32]; std::snprintf(nm, sizeof nm, "layer%d", l);
            dump_tensor(nm, x);
        }
    }
    ggml_tensor* enc_out = layer_norm(b, x, "encoder.layer_norm.weight", "encoder.layer_norm.bias",
                                      LN_EPS_ENCODER, err);
    if (!enc_out) { ggml_free(ctx); return false; }
    enc_out = ggml_mul(b.ctx, enc_out, i_nonpad);
    ggml_tensor* dbg_enc_out = nullptr;
    if (getenv("DS_DUMP_ENCODER")) {
        ggml_set_name(enc_out, "encoder_out_dbg");
        ggml_set_output(enc_out);
        dbg_enc_out = enc_out;
    }

    // ---- duration predictor ----
    {
        ggml_tensor* midi = embed(b, "midi_embed.weight", i_midi, err);
        if (!midi) { ggml_free(ctx); return false; }
        ggml_tensor* y = ggml_add(b.ctx, ggml_add(b.ctx, enc_out, midi), i_spk);
        y = linear(b, "dur_predictor.in_proj.weight", "dur_predictor.in_proj.bias", y, err);
        if (!y) { ggml_free(ctx); return false; }
        if (dump_dir) { dump_tensor("d_inproj", y); }
        if (cfg_.dur_use_pos_embed) {
            ggml_tensor* pf = embed(b, "dur_predictor.pos_embed.weight", i_posf, err);
            ggml_tensor* pr = embed(b, "dur_predictor.reverse_pos_embed.weight", i_posr, err);
            if (!pf || !pr) { ggml_free(ctx); return false; }
            y = ggml_add(b.ctx, ggml_add(b.ctx, y, pf), pr);
            if (dump_dir) { dump_tensor("d_pos", y); }
        }
        const int DH = cfg_.dur_hidden / cfg_.dur_heads;
        for (int blk = 0; blk < cfg_.dur_blocks; blk++) {
            const std::string bp = "dur_predictor.blocks." + std::to_string(blk);
            ggml_tensor* h = y;
            ggml_tensor* n = layer_norm(b, y, bp + ".norm_attn.weight", bp + ".norm_attn.bias",
                                        LN_EPS_DEFAULT, err);
            if (!n) { ggml_free(ctx); return false; }
            ggml_tensor* Wqkv = req(b, bp + ".attn.qkv.weight", err);
            ggml_tensor* Wo   = req(b, bp + ".attn.out_proj.weight", err);
            if (!Wqkv || !Wo) { ggml_free(ctx); return false; }
            ggml_tensor* qkv = ggml_mul_mat(ctx, Wqkv, n);
            if (dump_dir && blk == 0) { dump_tensor("d_b0_qkv", qkv); }
            std::vector<ggml_tensor*> heads;
            for (int hh = 0; hh < cfg_.dur_heads; hh++) {
                const size_t nb1 = (size_t)3 * cfg_.dur_hidden * sizeof(float);
                ggml_tensor* q = ggml_view_2d(ctx, qkv, DH, T, nb1, (size_t)hh * DH * sizeof(float));
                ggml_tensor* k = ggml_view_2d(ctx, qkv, DH, T, nb1,
                                              ((size_t)cfg_.dur_hidden + (size_t)hh * DH) * sizeof(float));
                ggml_tensor* v = ggml_view_2d(ctx, qkv, DH, T, nb1,
                                              ((size_t)2 * cfg_.dur_hidden + (size_t)hh * DH) * sizeof(float));
                ggml_tensor* s = ggml_mul_mat(ctx, k, q);
                s = ggml_scale(ctx, s, 1.0f / std::sqrt((float)DH));
                // per-head bias view: [T,T] slice of [T, H*T]
                ggml_tensor* bias_h = ggml_view_2d(ctx, i_dbias[blk], T, T, (size_t)T * sizeof(float),
                                                   (size_t)hh * T * T * sizeof(float));
                s = ggml_add(ctx, s, bias_h);
                s = ggml_soft_max(ctx, s);
                if (dump_dir && blk == 0 && hh == 0) { dump_tensor("d_b0_s0", s); }
                ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, v));
                if (dump_dir && blk == 0 && hh == 0) { dump_tensor("d_b0_vt0", vt); }
                ggml_tensor* ctxh = ggml_mul_mat(ctx, vt, s);
                if (dump_dir && blk == 0 && hh == 0) { dump_tensor("d_b0_ctx0", ctxh); }
                heads.push_back(ctxh);
            }
            ggml_tensor* cat = heads[0];
            for (int hh = 1; hh < cfg_.dur_heads; hh++) cat = ggml_concat(ctx, cat, heads[hh], 0);
            ggml_tensor* a = ggml_mul_mat(ctx, Wo, cat);
            if (dump_dir && blk == 0) { dump_tensor("d_b0_a", a); }
            y = ggml_add(ctx, h, a);
            y = ggml_mul(ctx, y, i_nonpad);
            if (dump_dir && blk == 0) { dump_tensor("d_b0_attn", y); }
            h = y;
            n = layer_norm(b, y, bp + ".norm_ffn.weight", bp + ".norm_ffn.bias", LN_EPS_DEFAULT, err);
            if (!n) { ggml_free(ctx); return false; }
            ggml_tensor* ffn = linear(b, bp + ".ffn_1.weight", bp + ".ffn_1.bias", n, err);
            if (!ffn) { ggml_free(ctx); return false; }
            ffn = ggml_gelu_erf(ctx, ffn);
            ffn = linear(b, bp + ".ffn_2.weight", bp + ".ffn_2.bias", ffn, err);
            if (!ffn) { ggml_free(ctx); return false; }
            y = ggml_add(ctx, h, ffn);
            y = ggml_mul(ctx, y, i_nonpad);
        }
        ggml_tensor* normed = layer_norm(b, y, "dur_predictor.out_norm.weight",
                                         "dur_predictor.out_norm.bias", LN_EPS_DEFAULT, err);
        if (!normed) { ggml_free(ctx); return false; }
        if (dump_dir) { dump_tensor("d_norm", normed); }
        ggml_tensor* logits = linear(b, "dur_predictor.out_proj.weight",
                                     "dur_predictor.out_proj.bias", normed, err);
        if (!logits) { ggml_free(ctx); return false; }
        ggml_set_name(logits, "logits");
        ggml_set_output(logits);

        // ---- execute ----
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, GRAPH_SIZE, false);
        ggml_build_forward_expand(gf, logits);
        ggml_gallocr_t galloc = ggml_gallocr_new(backend_->buft());
        if (!ggml_gallocr_alloc_graph(galloc, gf)) {
            if (err) *err = "gallocr alloc failed";
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
            return false;
        }
        // upload inputs
        ggml_backend_tensor_set(i_tokens, in.tokens.data(), 0, T * sizeof(int32_t));
        ggml_backend_tensor_set(i_lang, lang_ids.data(), 0, T * sizeof(int32_t));
        ggml_backend_tensor_set(i_onset, onset.data(), 0, T * sizeof(int32_t));
        ggml_backend_tensor_set(i_worddur, word_dur_tok.data(), 0, T * sizeof(float));
        ggml_backend_tensor_set(i_midi, in.ph_midi.data(), 0, T * sizeof(int32_t));
        ggml_backend_tensor_set(i_posf, pos_fwd.data(), 0, T * sizeof(int32_t));
        ggml_backend_tensor_set(i_posr, pos_rev.data(), 0, T * sizeof(int32_t));
        std::vector<int32_t> tokpos(T);
        for (int i = 0; i < T; i++) tokpos[i] = i;
        ggml_backend_tensor_set(i_tokpos, tokpos.data(), 0, T * sizeof(int32_t));
        ggml_backend_tensor_set(i_nonpad, nonpad.data(), 0, T * sizeof(float));
        ggml_backend_tensor_set(i_keymask, key_mask.data(), 0, T * sizeof(float));
        std::vector<float> spk(C, 0.0f);
        if (!in.spk_embed.empty()) std::memcpy(spk.data(), in.spk_embed.data(), C * sizeof(float));
        ggml_backend_tensor_set(i_spk, spk.data(), 0, C * sizeof(float));
        // zero pad tensor
        for (auto* t : b.extra_inputs) {
            if (t->name && std::strcmp(t->name, "zero_pad") == 0) {
                std::vector<float> z((size_t)C, 0.0f);
                ggml_backend_tensor_set(t, z.data(), 0, C * sizeof(float));
            }
        }
        for (int blk = 0; blk < cfg_.dur_blocks; blk++) {
            ggml_backend_tensor_set(i_dbias[blk], dbias_blocks[blk].data(), 0,
                                    (size_t)cfg_.dur_heads * T * T * sizeof(float));
        }

        ggml_status st = ggml_backend_graph_compute(backend_->handle(), gf);
        if (st != GGML_STATUS_SUCCESS) {
            if (err) *err = std::string("graph compute failed: ") + ggml_status_to_string(st);
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
            return false;
        }
        std::vector<float> host_logits((size_t)T);
        ggml_backend_tensor_get(logits, host_logits.data(), 0, (size_t)T * sizeof(float));
        if (const char* lp = getenv("DS_DUMP_LOGITS")) {
            FILE* fp = std::fopen(lp, "wb");
            if (fp) { std::fwrite(host_logits.data(), sizeof(float), host_logits.size(), fp); std::fclose(fp); }
        }
        if (dump_dir) {
            for (auto& [nm, t] : dumps) {
                std::vector<float> buf((size_t)ggml_nelements(t));
                ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
                std::string path = std::string(dump_dir) + "/" + nm + ".f32";
                FILE* fp = std::fopen(path.c_str(), "wb");
                if (fp) { std::fwrite(buf.data(), sizeof(float), buf.size(), fp); std::fclose(fp); }
            }
        }
        if (dbg_enc_out && getenv("DS_DUMP_ENCODER")) {
            std::vector<float> host_enc((size_t)C * T);
            ggml_backend_tensor_get(dbg_enc_out, host_enc.data(), 0, host_enc.size() * sizeof(float));
            FILE* fp = std::fopen(getenv("DS_DUMP_ENCODER"), "wb");
            if (fp) { std::fwrite(host_enc.data(), sizeof(float), host_enc.size(), fp); std::fclose(fp); }
        }
        ggml_gallocr_free(galloc);

        if (!compute_ph_dur(in, host_logits.data(), out)) {
            if (err) *err = "word softmax failed";
            ggml_free(ctx);
            return false;
        }
    }
    ggml_free(ctx);
    return true;
}

bool DurationStage::compute_ph_dur(const DurationInputs& in, const float* logits,
                                   DurationOutputs* out) {
    const int T = (int)in.tokens.size();
    const int W = (int)in.word_div.size();
    std::vector<std::vector<int>> members(W);
    int t = 0;
    for (int w = 0; w < W; w++) {
        for (int i = 0; i < in.word_div[w] && t < T; i++) members[w].push_back(t++);
    }
    std::vector<float> logp(T, 0.0f);
    for (int w = 0; w < W; w++) {
        float mx = -INFINITY;
        for (int idx : members[w]) {
            float v = in.tokens[idx] != 0 ? logits[idx] : -1e4f;
            mx = std::max(mx, v);
        }
        float sum = 0.0f;
        for (int idx : members[w]) {
            float v = in.tokens[idx] != 0 ? logits[idx] : -1e4f;
            sum += std::exp(v - mx);
        }
        const float log_norm = mx + std::log(std::max(sum, 1e-8f));
        for (int idx : members[w]) {
            float v = in.tokens[idx] != 0 ? logits[idx] : -1e4f;
            logp[idx] = (in.tokens[idx] != 0) ? (v - log_norm) : 0.0f;
        }
    }
    out->ph_dur.assign(T, 0.0f);
    for (int w = 0; w < W; w++) {
        for (int idx : members[w]) {
            out->ph_dur[idx] = std::exp(logp[idx]) * (float)in.word_dur[w];
        }
    }
    // integerise: cumsum -> round-half-even -> diff (RhythmRegulator normalisation is redundant for rel)
    out->ph_dur_frames.assign(T, 0);
    float acc = 0.0f;
    int prev = 0;
    for (int i = 0; i < T; i++) {
        acc += out->ph_dur[i];
        const long rounded = std::lrintf(acc);  // default FE_TONEAREST (half-even)
        out->ph_dur_frames[i] = (int32_t)(rounded - prev);
        prev = (int)rounded;
    }
    return true;
}

} // namespace ds

