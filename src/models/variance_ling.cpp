#include "models/variance_ling.h"

#include <cmath>

#include "models/graph_common.h"

namespace ds {
namespace {
constexpr float LN_EPS_ENC  = 1e-12f;
constexpr float LN_EPS_MISC = 1e-5f;
} // namespace

bool VarianceLinguisticStage::load(const std::string& model_dir, Backend* backend,
                                   const Config& cfg, std::string* err) {
    backend_ = backend;
    cfg_     = cfg;
    mod_ = ModuleFile::load(model_dir + "/linguistic.var.gguf", backend->handle(), backend->buft(), err);
    if (!mod_) return false;
    return true;
}

bool VarianceLinguisticStage::run(const std::vector<int32_t>& tokens,
                                  const std::vector<int32_t>& languages,
                                  const std::vector<int32_t>& ph_dur, std::vector<float>* enc_out,
                                  int* n_tokens, std::string* err) {
    const int C = cfg_.hidden_size;
    const int Tph = (int)tokens.size();
    if (Tph <= 0 || (int)ph_dur.size() != Tph) {
        if (err) *err = "invalid tokens/ph_dur";
        return false;
    }
    *n_tokens = Tph;

    std::vector<int32_t> pos(Tph), lang_ids(Tph);
    std::vector<float> phdur(Tph), nonpad(Tph), keymask(Tph, 0.0f);
    for (int i = 0; i < Tph; i++) {
        pos[i] = i;
        lang_ids[i] = languages.empty() ? 0 : languages[i];
        phdur[i] = cfg_.use_variance_scaling ? std::log1p((float)ph_dur[i]) : (float)ph_dur[i];
        nonpad[i] = tokens[i] != 0 ? 1.0f : 0.0f;
        if (tokens[i] == 0) keymask[i] = -INFINITY;
    }

    ggml_init_params ip = { 256ull * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) { if (err) *err = "ggml_init failed"; return false; }
    GraphCtx c; c.ctx = ctx; c.mod = mod_.get(); c.cfg = &cfg_; c.prefix = prefix_;

    auto t1i = [&](const char* nm, int n) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        ggml_set_name(t, nm); ggml_set_input(t); return t;
    };
    auto t1f = [&](const char* nm, int n) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_set_name(t, nm); ggml_set_input(t); return t;
    };
    auto t2f = [&](const char* nm, int n0, int n1) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, nm); ggml_set_input(t); return t;
    };

    ggml_tensor* i_tok    = t1i("tokens", Tph);
    ggml_tensor* i_lang   = t1i("languages", Tph);
    ggml_tensor* i_dur    = t1f("ph_dur", Tph);
    ggml_tensor* i_pos    = t1i("pos", Tph);
    ggml_tensor* i_nonpad = t2f("nonpad", 1, Tph);
    ggml_tensor* i_keymask= t2f("keymask", Tph, 1);
    ggml_tensor* i_zero   = t2f("zero", C, 1);

    ggml_tensor* txt = g_embed(c, "txt_embed.weight", i_tok, err);
    if (!txt) { ggml_free(ctx); return false; }
    txt = ggml_scale(ctx, txt, std::sqrt((float)C));
    ggml_tensor* dur_e = g_linear(c, "ph_dur_embed", ggml_reshape_2d(ctx, i_dur, 1, Tph), err);
    if (!dur_e) { ggml_free(ctx); return false; }
    ggml_tensor* extra = dur_e;
    if (cfg_.use_lang_id) {
        ggml_tensor* le = g_embed(c, "lang_embed.weight", i_lang, err);
        if (!le) { ggml_free(ctx); return false; }
        extra = ggml_add(ctx, extra, le);
    }
    ggml_tensor* x = ggml_mul(ctx, ggml_add(ctx, txt, extra), i_nonpad);
    for (int l = 0; l < cfg_.enc_layers; l++) {
        const std::string lp = "encoder.layers." + std::to_string(l);
        ggml_tensor* h = x;
        ggml_tensor* n = g_layernorm(c, x, lp + ".op.layer_norm1", LN_EPS_ENC, err);
        if (!n) { ggml_free(ctx); return false; }
        ggml_tensor* a = g_enc_attention(c, n, i_pos, i_keymask, "encoder.layers.", l, C,
                                         cfg_.num_heads, cfg_.rope_theta, err);
        if (!a) { ggml_free(ctx); return false; }
        x = ggml_mul(ctx, ggml_add(ctx, h, a), i_nonpad);
        h = x;
        n = g_layernorm(c, x, lp + ".op.layer_norm2", LN_EPS_ENC, err);
        if (!n) { ggml_free(ctx); return false; }
        ggml_tensor* f = g_enc_ffn(c, n, i_zero, "encoder.layers.", l, C, cfg_.enc_ffn_kernel, err);
        if (!f) { ggml_free(ctx); return false; }
        x = ggml_mul(ctx, ggml_add(ctx, h, f), i_nonpad);
    }
    ggml_tensor* out = g_layernorm(c, x, "encoder.layer_norm", LN_EPS_MISC, err);
    if (!out) { ggml_free(ctx); return false; }
    out = ggml_mul(ctx, out, i_nonpad);
    ggml_set_name(out, "encoder_out");
    ggml_set_output(out);

    std::vector<float> zeros((size_t)C, 0.0f);
    GraphFeeds feeds = {
        {i_tok, {tokens.data(), Tph * 4}},
        {i_lang, {lang_ids.data(), Tph * 4}},
        {i_dur, {phdur.data(), Tph * 4}},
        {i_pos, {pos.data(), Tph * 4}},
        {i_nonpad, {nonpad.data(), Tph * 4}},
        {i_keymask, {keymask.data(), Tph * 4}},
        {i_zero, {zeros.data(), C * 4}},
    };
    const bool ok = g_run_graph(backend_, ctx, out, enc_out, feeds, "var-linguistic", err);
    ggml_free(ctx);
    return ok;
}

} // namespace ds
