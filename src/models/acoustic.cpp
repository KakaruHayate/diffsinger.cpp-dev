#include "models/acoustic.h"

#include "models/graph_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <thread>

#include "common/log.h"
#include "ggml-alloc.h"

namespace ds {
namespace {

constexpr float LN_EPS_ENC  = 1e-12f;
constexpr float LN_EPS_MISC = 1e-5f;
constexpr float LN_EPS_AUX  = 1e-6f;

// thin wrappers over the shared graph helpers so the stage code stays terse
using Ctx = GraphCtx;

inline ggml_tensor* req(Ctx& c, const std::string& name, std::string* err) {
    return g_req(c, name, err);
}
inline ggml_tensor* linear(Ctx& c, const std::string& name, ggml_tensor* x, std::string* err) {
    return g_linear(c, name, x, err);
}
inline ggml_tensor* layernorm(Ctx& c, ggml_tensor* x, const std::string& name, float eps,
                              std::string* err) {
    return g_layernorm(c, x, name, eps, err);
}
inline ggml_tensor* embed(Ctx& c, const std::string& name, ggml_tensor* ids, std::string* err) {
    return g_embed(c, name, ids, err);
}
inline ggml_tensor* enc_attention(Ctx& c, ggml_tensor* x, ggml_tensor* pos, ggml_tensor* mask,
                                  int layer, std::string* err) {
    return g_enc_attention(c, x, pos, mask, "encoder.layers.", layer, c.cfg->hidden_size,
                           c.cfg->num_heads, c.cfg->rope_theta, err);
}
inline ggml_tensor* enc_ffn(Ctx& c, ggml_tensor* x, ggml_tensor* zero, int layer,
                            std::string* err) {
    return g_enc_ffn(c, x, zero, "encoder.layers.", layer, c.cfg->hidden_size,
                     c.cfg->enc_ffn_kernel, err);
}
inline ggml_tensor* dwconv_taps(Ctx& c, const std::string& name, ggml_tensor* x, int kernel,
                                ggml_tensor* zero, std::string* err) {
    return g_dwconv_taps(c, name, x, kernel, zero, err);
}
inline ggml_tensor* conv1d(Ctx& c, const std::string& name, ggml_tensor* x, int pad,
                           ggml_tensor* zero, std::string* err) {
    return g_conv1d_taps(c, name, x, pad, zero, err);
}
// ---- host helpers -------------------------------------------------------

void compute_mel2ph(const std::vector<int32_t>& tokens, const std::vector<int32_t>& dur,
                    int T, std::vector<int32_t>* mel2ph) {
    const int Tph = (int)tokens.size();
    mel2ph->assign(T, 0);
    int t = 0;
    for (int i = 0; i < Tph && t < T; i++) {
        int d = std::max(0, dur[i]) * (tokens[i] != 0 ? 1 : 0);
        for (int k = 0; k < d && t < T; k++) (*mel2ph)[t++] = i + 1;
    }
}

void compute_stretch(const std::vector<int32_t>& tokens, const std::vector<int32_t>& dur,
                     const std::vector<int32_t>& mel2ph, std::vector<int32_t>* idx) {
    const int T = (int)mel2ph.size();
    const int Tph = (int)tokens.size();
    std::vector<float> dur2(Tph + 1, 1.0f);
    for (int i = 0; i < Tph; i++) {
        dur2[i + 1] = (float)(std::max(0, dur[i]) * (tokens[i] != 0 ? 1 : 0));
    }
    std::vector<float> mel2dur(T), den(T, 0.0f);
    for (int t = 0; t < T; t++) {
        const int m = std::min(std::max(mel2ph[t], 0), Tph);
        mel2dur[t] = dur2[m];
        if (t > 0) {
            den[t] = den[t - 1] + 1.0f - ((mel2ph[t] > mel2ph[t - 1]) ? mel2dur[t - 1] : 0.0f);
        }
    }
    idx->assign(T, 0);
    for (int t = 0; t < T; t++) {
        if (mel2ph[t] <= 0 || mel2dur[t] <= 0.0f) { (*idx)[t] = 0; continue; }
        const float s = den[t] / mel2dur[t];
        const long v = std::lrintf(1000.0f * s);
        (*idx)[t] = (int)std::min<long>(std::max<long>(v, 0), 1000);
    }
}

// PyTorch GRU (single layer, unidirectional), input [C,T] channel-major.
// The recurrent loop is inherently sequential; parallelise across output channels with a
// spin barrier (the acoustic condition network spends most of its host time here).
std::vector<float> host_gru(const std::vector<float>& wih, const std::vector<float>& whh,
                            const std::vector<float>& bih, const std::vector<float>& bhh,
                            const std::vector<float>& x, int C, int T) {
    std::vector<float> out((size_t)C * T, 0.0f), h((size_t)C, 0.0f);
    if (T <= 0 || C <= 0) return out;
    auto sig = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };

    int nthreads = (int)std::thread::hardware_concurrency();
    if (nthreads <= 0) nthreads = 4;
    nthreads = std::max(1, std::min(nthreads, 32));
    nthreads = std::min(nthreads, C);
    if (nthreads <= 1) {
        for (int t = 0; t < T; t++) {
            const float* xt = &x[(size_t)t * C];
            for (int o = 0; o < C; o++) {
                float gir = bih[o], giz = bih[C + o], gin = bih[2 * C + o];
                float ghr = bhh[o], ghz = bhh[C + o], ghn = bhh[2 * C + o];
                const float* wir = &wih[(size_t)o * C];
                const float* wiz = &wih[(size_t)(C + o) * C];
                const float* win = &wih[(size_t)(2 * C + o) * C];
                const float* whr = &whh[(size_t)o * C];
                const float* whz = &whh[(size_t)(C + o) * C];
                const float* whn = &whh[(size_t)(2 * C + o) * C];
                for (int i = 0; i < C; i++) {
                    gir += wir[i] * xt[i];
                    giz += wiz[i] * xt[i];
                    gin += win[i] * xt[i];
                    ghr += whr[i] * h[i];
                    ghz += whz[i] * h[i];
                    ghn += whn[i] * h[i];
                }
                const float r = sig(gir + ghr);
                const float z = sig(giz + ghz);
                const float n = std::tanh(gin + r * ghn);
                h[o] = (1.0f - z) * n + z * h[o];
                out[(size_t)t * C + o] = h[o];
            }
        }
        return out;
    }

    std::atomic<int> arrived{0};
    std::atomic<int> generation{0};
    auto barrier = [&]() {
        const int g = generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == nthreads - 1) {
            arrived.store(0, std::memory_order_relaxed);
            generation.fetch_add(1, std::memory_order_release);
        } else {
            while (generation.load(std::memory_order_acquire) == g) std::this_thread::yield();
        }
    };
    auto worker = [&](int tid) {
        const int o0 = C * tid / nthreads;
        const int o1 = C * (tid + 1) / nthreads;
        const int ns = o1 - o0;
        std::vector<float> gr(ns), gz(ns), gn(ns);
        for (int t = 0; t < T; t++) {
            const float* xt = &x[(size_t)t * C];
            for (int k = 0; k < ns; k++) {
                const int o = o0 + k;
                float gir = bih[o], giz = bih[C + o], gin = bih[2 * C + o];
                float ghr = bhh[o], ghz = bhh[C + o], ghn = bhh[2 * C + o];
                const float* wir = &wih[(size_t)o * C];
                const float* wiz = &wih[(size_t)(C + o) * C];
                const float* win = &wih[(size_t)(2 * C + o) * C];
                const float* whr = &whh[(size_t)o * C];
                const float* whz = &whh[(size_t)(C + o) * C];
                const float* whn = &whh[(size_t)(2 * C + o) * C];
                for (int i = 0; i < C; i++) {
                    gir += wir[i] * xt[i];
                    giz += wiz[i] * xt[i];
                    gin += win[i] * xt[i];
                    ghr += whr[i] * h[i];
                    ghz += whz[i] * h[i];
                    ghn += whn[i] * h[i];
                }
                gr[k] = sig(gir + ghr);
                gz[k] = sig(giz + ghz);
                gn[k] = std::tanh(gin + gr[k] * ghn);
            }
            barrier();
            for (int k = 0; k < ns; k++) {
                const int o = o0 + k;
                h[o] = (1.0f - gz[k]) * gn[k] + gz[k] * h[o];
                out[(size_t)t * C + o] = h[o];
            }
            barrier();
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(nthreads - 1);
    for (int tid = 1; tid < nthreads; tid++) pool.emplace_back(worker, tid);
    worker(0);
    for (auto& th : pool) th.join();
    return out;
}

inline bool run_graph(Backend* be, ggml_context* ctx, ggml_tensor* out, std::vector<float>* dst,
                      const GraphFeeds& feeds, const char* what, std::string* err,
                      const std::vector<std::pair<std::string, ggml_tensor*>>* dumps = nullptr,
                      const char* dump_dir = nullptr) {
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(be->buft());
    if (!ggml_gallocr_alloc_graph(ga, gf)) {
        if (err) *err = std::string("gallocr alloc failed (") + what + ")";
        ggml_gallocr_free(ga);
        return false;
    }
    for (auto& f : feeds) {
        if (!f.first->buffer) { std::printf("[stage] feed tensor without buffer: %s\n", f.first->name); }
        ggml_backend_tensor_set(f.first, f.second.first, 0, f.second.second);
    }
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
} // namespace

bool AcousticStage::load(const std::string& model_dir, Backend* backend, const Config& cfg,
                         std::string* err) {
    backend_ = backend;
    cfg_     = cfg;
    mod_ = ModuleFile::load(model_dir + "/acoustic.gguf", backend->handle(), backend->buft(), err);
    if (!mod_) return false;
    auto read = [&](const std::string& name, std::vector<float>* v) {
        ggml_tensor* t = mod_->get(name);
        if (!t) return false;
        v->resize((size_t)ggml_nelements(t));
        ggml_backend_tensor_get(t, v->data(), 0, v->size() * sizeof(float));
        return true;
    };
    if (!read("fs2.stretch_embed_rnn.weight_ih_l0", &gru_wih_) ||
        !read("fs2.stretch_embed_rnn.weight_hh_l0", &gru_whh_) ||
        !read("fs2.stretch_embed_rnn.bias_ih_l0", &gru_bih_) ||
        !read("fs2.stretch_embed_rnn.bias_hh_l0", &gru_bhh_)) {
        if (err) *err = "missing stretch_embed_rnn weights";
        return false;
    }
    LynxNet2Config vc;
    vc.in_dims = cfg_.mel_bins;
    vc.n_feats = 1;
    vc.num_channels = cfg_.acoustic_channels;
    vc.num_layers = cfg_.acoustic_layers;
    vc.kernel = cfg_.acoustic_kernel;
    vc.hidden = cfg_.hidden_size;
    vc.glu = "softsign";
    vc.conditioner_cache = true;
    if (!velocity_.load(mod_.get(), "diffusion.velocity_fn", vc, backend, err)) return false;
    return true;
}

bool AcousticStage::run_condition(const AcousticInputs& in, std::vector<float>* condition,
                                  int* n_frames, std::string* err) {
    const int C = cfg_.hidden_size;
    const int Tph = (int)in.tokens.size();
    const int T = (int)in.f0.size();
    if (T <= 0) { if (err) *err = "empty f0"; return false; }
    *n_frames = T;

    std::vector<int32_t> mel2ph, stretch_idx;
    compute_mel2ph(in.tokens, in.durations, T, &mel2ph);
    compute_stretch(in.tokens, in.durations, mel2ph, &stretch_idx);

    std::vector<int32_t> token_pos(Tph), lang_ids(Tph);
    std::vector<float> dur_tok(Tph), nonpad(Tph), key_mask(Tph, 0.0f);
    for (int i = 0; i < Tph; i++) {
        token_pos[i] = i;
        lang_ids[i] = in.languages.empty() ? 0 : (in.tokens[i] != 0 ? in.languages[i] : 0);
        dur_tok[i] = cfg_.use_variance_scaling ? std::log1p((float)in.durations[i])
                                               : (float)in.durations[i];
        nonpad[i] = in.tokens[i] != 0 ? 1.0f : 0.0f;
        if (in.tokens[i] == 0) key_mask[i] = -INFINITY;
    }

    std::vector<float> sine_table((size_t)C * 1001);
    {
        const int half = C / 2;
        const float scale = std::log(10000.0f) / (float)(half - 1);
        for (int s = 0; s <= 1000; s++) {
            for (int i = 0; i < half; i++) {
                const float v = (float)s * std::exp(-(float)i * scale);
                sine_table[(size_t)s * C + i] = std::sin(v);
                sine_table[(size_t)s * C + half + i] = std::cos(v);
            }
        }
    }

    if (const char* dd = getenv("DS_ACOUSTIC_DUMP")) {
        std::string path = std::string(dd) + "/stretch_idx.i32";
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (fp) { std::fwrite(stretch_idx.data(), sizeof(int32_t), stretch_idx.size(), fp); std::fclose(fp); }
    }
    std::vector<float> f0_mel(T), vib(T), voicing(T), tension(T), key_shift(T), speed(T);
    const float vs_br = cfg_.use_variance_scaling ? 1.0f / 96.0f : 1.0f;
    const float vs_vc = cfg_.use_variance_scaling ? 1.0f / 96.0f : 1.0f;
    const float vs_tn = cfg_.use_variance_scaling ? 0.1f : 1.0f;
    const float vs_ks = cfg_.use_variance_scaling ? 1.0f / 12.0f : 1.0f;
    for (int t = 0; t < T; t++) {
        f0_mel[t] = std::log(1.0f + in.f0[t] / 700.0f);
        vib[t] = in.breathiness[t] * vs_br;
        voicing[t] = in.voicing[t] * vs_vc;
        tension[t] = in.tension[t] * vs_tn;
        const float g = std::min(1.0f, std::max(-1.0f, in.gender[t]));
        const float mask = g < 0.0f ? 1.0f : 0.0f;
        const float range = mask * std::fabs(cfg_.shift_min) + (1.0f - mask) * cfg_.shift_max;
        key_shift[t] = g * range * vs_ks;
        speed[t] = std::min(cfg_.speed_max, std::max(cfg_.speed_min, in.velocity[t]));
    }

    // ---------- graph A: encoder + mel2ph gather + stretch embedding ----------
    ggml_init_params ip = { 256ull * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) { if (err) *err = "ggml_init failed"; return false; }
    Ctx c; c.ctx = ctx; c.mod = mod_.get(); c.cfg = &cfg_; c.prefix = "fs2.";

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

    ggml_tensor* i_tokens  = t1i("tokens", Tph);
    ggml_tensor* i_lang    = t1i("lang_ids", Tph);
    ggml_tensor* i_dur     = t1f("dur_tok", Tph);
    ggml_tensor* i_pos     = t1i("token_pos", Tph);
    ggml_tensor* i_nonpad  = t2f("nonpad", 1, Tph);
    ggml_tensor* i_keymask = t2f("key_mask", Tph, 1);
    ggml_tensor* i_mel2ph  = t1i("mel2ph", T);
    ggml_tensor* i_stretch = t1i("stretch_idx", T);
    ggml_tensor* i_sine    = t2f("sine_table", C, 1001);
    ggml_tensor* i_zero1   = t2f("zero_pad_1", C, 1);
    ggml_tensor* i_zeroC   = t2f("zero_pad_c", C, 1);

    ggml_tensor* txt = embed(c, "txt_embed.weight", i_tokens, err);
    if (!txt) { ggml_free(ctx); return false; }
    txt = ggml_scale(ctx, txt, std::sqrt((float)C));
    ggml_tensor* dur_e = linear(c, "dur_embed", ggml_reshape_2d(ctx, i_dur, 1, Tph), err);
    if (!dur_e) { ggml_free(ctx); return false; }
    ggml_tensor* extra = dur_e;
    if (cfg_.use_lang_id) {
        ggml_tensor* le = embed(c, "lang_embed.weight", i_lang, err);
        if (!le) { ggml_free(ctx); return false; }
        extra = ggml_add(ctx, extra, le);
    }
    ggml_tensor* x = ggml_mul(ctx, ggml_add(ctx, txt, extra), i_nonpad);
    for (int l = 0; l < cfg_.enc_layers; l++) {
        const std::string lp = "encoder.layers." + std::to_string(l);
        ggml_tensor* h = x;
        ggml_tensor* n = layernorm(c, x, lp + ".op.layer_norm1", LN_EPS_ENC, err);
        if (!n) { ggml_free(ctx); return false; }
        ggml_tensor* a = enc_attention(c, n, i_pos, i_keymask, l, err);
        if (!a) { ggml_free(ctx); return false; }
        x = ggml_mul(ctx, ggml_add(ctx, h, a), i_nonpad);
        h = x;
        n = layernorm(c, x, lp + ".op.layer_norm2", LN_EPS_ENC, err);
        if (!n) { ggml_free(ctx); return false; }
        ggml_tensor* f = enc_ffn(c, n, i_zero1, l, err);
        if (!f) { ggml_free(ctx); return false; }
        x = ggml_mul(ctx, ggml_add(ctx, h, f), i_nonpad);
    }
    ggml_tensor* enc = layernorm(c, x, "encoder.layer_norm", LN_EPS_MISC, err);
    if (!enc) { ggml_free(ctx); return false; }
    enc = ggml_mul(ctx, enc, i_nonpad);
    const char* dump_dir = getenv("DS_ACOUSTIC_DUMP");
    std::vector<std::pair<std::string, ggml_tensor*>> dumps;
    auto dump = [&](const char* nm, ggml_tensor* t) {
        if (!dump_dir) return;
        ggml_set_name(t, nm); ggml_set_output(t); dumps.emplace_back(nm, t);
    };
    dump("enc", enc);
    ggml_tensor* enc_pad = ggml_concat(ctx, i_zeroC, enc, 1);
    ggml_tensor* cond_pre = ggml_get_rows(ctx, enc_pad, i_mel2ph);
    dump("gather", cond_pre);
    if (cfg_.use_stretch_embed) {
        ggml_tensor* table = linear(c, "stretch_embed.1", i_sine, err);
        if (!table) { ggml_free(ctx); return false; }
        table = ggml_gelu_erf(ctx, table);
        table = linear(c, "stretch_embed.3", table, err);
        if (!table) { ggml_free(ctx); return false; }
        ggml_tensor* se = ggml_get_rows(ctx, table, i_stretch);
        dump("stretch", se);
        cond_pre = ggml_add(ctx, cond_pre, se);
    }
    dump("cond_pre", cond_pre);
    ggml_set_name(cond_pre, "cond_pre");
    ggml_set_output(cond_pre);
    {
        const float one = 1.0f;
        std::vector<float> zeros((size_t)C, 0.0f);
        std::vector<std::pair<ggml_tensor*, std::pair<const void*, size_t>>> feeds = {
            {i_tokens, {in.tokens.data(), Tph * 4}},
            {i_lang, {lang_ids.data(), Tph * 4}},
            {i_dur, {dur_tok.data(), Tph * 4}},
            {i_pos, {token_pos.data(), Tph * 4}},
            {i_nonpad, {nonpad.data(), Tph * 4}},
            {i_keymask, {key_mask.data(), Tph * 4}},
            {i_mel2ph, {mel2ph.data(), T * 4}},
            {i_stretch, {stretch_idx.data(), T * 4}},
            {i_sine, {sine_table.data(), sine_table.size() * 4}},
            {i_zero1, {zeros.data(), C * 4}},
            {i_zeroC, {zeros.data(), C * 4}},
        };
        (void)one;
        if (!run_graph(backend_, ctx, cond_pre, condition, feeds, "condition-pre", err, &dumps, dump_dir)) {
            ggml_free(ctx); return false;
        }
    }
    // host GRU on the pre-GRU condition
    std::vector<float> gru_out = host_gru(gru_wih_, gru_whh_, gru_bih_, gru_bhh_, *condition, C, T);
    if (const char* dd = getenv("DS_ACOUSTIC_DUMP")) {
        std::string path = std::string(dd) + "/gru_out.f32";
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (fp) { std::fwrite(gru_out.data(), sizeof(float), gru_out.size(), fp); std::fclose(fp); }
    }
    ggml_free(ctx);

    // ---------- graph B: add rnn residual + pitch/variance/key/speed/spk ----------
    ctx = ggml_init(ip);
    if (!ctx) { if (err) *err = "ggml_init failed"; return false; }
    Ctx c2; c2.ctx = ctx; c2.mod = mod_.get(); c2.cfg = &cfg_; c2.prefix = "fs2.";
    ggml_tensor* j_cond = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
    ggml_set_name(j_cond, "cond_pre"); ggml_set_input(j_cond);
    ggml_tensor* j_gru = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
    ggml_set_name(j_gru, "gru_out"); ggml_set_input(j_gru);
    ggml_tensor* j_f0 = t2f("f0_mel", 1, T);
    ggml_tensor* j_br = t2f("breathiness", 1, T);
    ggml_tensor* j_vc = t2f("voicing", 1, T);
    ggml_tensor* j_tn = t2f("tension", 1, T);
    ggml_tensor* j_ks = t2f("key_shift", 1, T);
    ggml_tensor* j_spd = t2f("speed", 1, T);
    ggml_tensor* j_spk = t2f("spk_embed", C, T);

    ggml_tensor* cond = ggml_add(ctx, j_cond, j_gru);
    const char* dump_dir2 = getenv("DS_ACOUSTIC_DUMP");
    std::vector<std::pair<std::string, ggml_tensor*>> dumps2;
    auto dump2 = [&](const char* nm, ggml_tensor* t) {
        if (!dump_dir2) return;
        ggml_set_name(t, nm); ggml_set_output(t); dumps2.emplace_back(nm, t);
    };
    {
        ggml_tensor* pe = linear(c2, "pitch_embed", j_f0, err);
        if (!pe) { ggml_free(ctx); return false; }
        dump2("cond_pitch", pe);
        cond = ggml_add(ctx, cond, pe);
    }
    {
        for (const auto& v : cfg_.variance_embed_list) {
            ggml_tensor* src = nullptr;
            if (v == "breathiness") src = j_br;
            else if (v == "voicing") src = j_vc;
            else if (v == "tension") src = j_tn;
            if (!src) continue;
            ggml_tensor* y = linear(c2, "variance_embeds." + v, src, err);
            if (!y) { ggml_free(ctx); return false; }
            dump2(("cond_" + v).c_str(), y);
            cond = ggml_add(ctx, cond, y);
        }
    }
    {
        ggml_tensor* y = linear(c2, "key_shift_embed", j_ks, err);
        if (!y) { ggml_free(ctx); return false; }
        dump2("cond_key", y);
        cond = ggml_add(ctx, cond, y);
        y = linear(c2, "speed_embed", j_spd, err);
        if (!y) { ggml_free(ctx); return false; }
        dump2("cond_speed", y);
        cond = ggml_add(ctx, cond, y);
    }
    cond = ggml_add(ctx, cond, j_spk);
    ggml_set_name(cond, "condition");
    ggml_set_output(cond);
    {
        std::vector<float> spk = in.spk_embed;
        spk.resize((size_t)C * T, 0.0f);
        std::vector<std::pair<ggml_tensor*, std::pair<const void*, size_t>>> feeds = {
            {j_cond, {condition->data(), condition->size() * sizeof(float)}},
            {j_gru, {gru_out.data(), gru_out.size() * sizeof(float)}},
            {j_f0, {f0_mel.data(), T * 4}},
            {j_br, {vib.data(), T * 4}},
            {j_vc, {voicing.data(), T * 4}},
            {j_tn, {tension.data(), T * 4}},
            {j_ks, {key_shift.data(), T * 4}},
            {j_spd, {speed.data(), T * 4}},
            {j_spk, {spk.data(), spk.size() * 4}},
        };
        std::vector<float> out;
        if (!run_graph(backend_, ctx, cond, &out, feeds, "condition", err, &dumps2, dump_dir2)) {
            ggml_free(ctx); return false;
        }
        *condition = std::move(out);
    }
    ggml_free(ctx);
    return true;
}

bool AcousticStage::run_aux(const std::vector<float>& condition, int T, std::vector<float>* mel,
                            std::string* err) {
    const int C = cfg_.hidden_size, AC = cfg_.aux_channels, K = cfg_.aux_kernel;
    ggml_init_params ip = { 256ull * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) { if (err) *err = "ggml_init failed"; return false; }
    Ctx c; c.ctx = ctx; c.mod = mod_.get(); c.cfg = &cfg_; c.prefix = "aux_decoder.decoder.";
    ggml_tensor* i_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
    ggml_set_name(i_x, "cond"); ggml_set_input(i_x);
    ggml_tensor* i_zero = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, AC, K / 2);
    ggml_set_name(i_zero, "zero_pad"); ggml_set_input(i_zero);
    ggml_tensor* i_zero_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, K / 2);
    ggml_set_name(i_zero_in, "zero_pad_in"); ggml_set_input(i_zero_in);
    ggml_tensor* i_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(i_b, "b"); ggml_set_input(i_b);

    ggml_tensor* x = conv1d(c, "inconv", i_x, (K - 1) / 2, i_zero_in, err);
    if (!x) { ggml_free(ctx); return false; }
    for (int l = 0; l < cfg_.aux_layers; l++) {
        const std::string p = "conv." + std::to_string(l) + ".";
        ggml_tensor* h = x;
        ggml_tensor* d = dwconv_taps(c, p + "dwconv", x, K, i_zero, err);
        if (!d) { ggml_free(ctx); return false; }
        ggml_tensor* n = layernorm(c, d, p + "norm", LN_EPS_AUX, err);
        if (!n) { ggml_free(ctx); return false; }
        ggml_tensor* y = linear(c, p + "pwconv1", n, err);
        if (!y) { ggml_free(ctx); return false; }
        y = ggml_gelu_erf(ctx, y);
        y = linear(c, p + "pwconv2", y, err);
        if (!y) { ggml_free(ctx); return false; }
        ggml_tensor* gamma = req(c, p + "gamma", err);
        if (!gamma) { ggml_free(ctx); return false; }
        y = ggml_mul(ctx, y, gamma);
        x = ggml_add(ctx, h, y);
    }
    ggml_tensor* y = conv1d(c, "outconv", x, (K - 1) / 2, i_zero, err);
    if (!y) { ggml_free(ctx); return false; }
    const float k = (cfg_.spec_max - cfg_.spec_min) / 2.0f;
    y = ggml_scale(ctx, y, k);
    y = ggml_add(ctx, y, i_b);
    ggml_set_name(y, "mel");
    ggml_set_output(y);
    const float b = (cfg_.spec_max + cfg_.spec_min) / 2.0f;
    std::vector<float> zeros((size_t)AC * (K / 2), 0.0f);
    std::vector<float> zeros_in((size_t)C * (K / 2), 0.0f);
    std::vector<std::pair<ggml_tensor*, std::pair<const void*, size_t>>> feeds = {
        {i_x, {condition.data(), condition.size() * sizeof(float)}},
        {i_zero, {zeros.data(), zeros.size() * 4}},
        {i_zero_in, {zeros_in.data(), zeros_in.size() * 4}},
        {i_b, {&b, sizeof(float)}},
    };
    std::vector<float> out;
    if (!run_graph(backend_, ctx, y, &out, feeds, "aux", err)) {
        ggml_free(ctx); return false;
    }
    *mel = std::move(out);
    ggml_free(ctx);
    return true;
}

bool AcousticStage::run_reflow(const std::vector<float>& condition,
                              const std::vector<float>& aux_mel, const std::vector<float>& noise,
                              float depth, int steps, int T, std::vector<float>* mel,
                              std::string* err, bool cache_dit, int cache_fn, int cache_warmup,
                              float cache_thr) {
    const int M = cfg_.mel_bins;
    const float k = (cfg_.spec_max - cfg_.spec_min) / 2.0f;
    const float b = (cfg_.spec_max + cfg_.spec_min) / 2.0f;
    const float t_start = std::max(1.0f - depth, cfg_.t_start);
    std::vector<float> x((size_t)M * T), v((size_t)M * T);
    for (size_t i = 0; i < x.size(); i++) {
        x[i] = t_start * ((aux_mel[i] - b) / k) + (1.0f - t_start) * noise[i];
    }
    const int n_steps = std::max(1, steps);
    const float dt = (1.0f - t_start) / (float)n_steps;
    const int fn = cache_dit ? std::max(1, cache_fn) : 1;
    const int warm = cache_dit ? std::max(0, cache_warmup) : 0;
    std::vector<float> x_fresh;   // x snapshot at the last fresh velocity evaluation
    std::vector<float> delta;
    const char* rf_dump = getenv("DS_ACOUSTIC_REFLOW_DUMP");
    auto write_f32 = [&](const char* nm, const std::vector<float>& buf) {
        if (!rf_dump) return;
        std::string path = std::string(rf_dump) + "/" + nm + ".f32";
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (fp) { std::fwrite(buf.data(), sizeof(float), buf.size(), fp); std::fclose(fp); }
    };
    write_f32("rf_x0", x);
    write_f32("rf_cond", condition);
    write_f32("rf_aux", aux_mel);
    write_f32("rf_noise", noise);
    for (int s = 0; s < n_steps; s++) {
        const float t = ((float)s * dt + t_start) * cfg_.time_scale_factor;
        // cache-dit: reuse the previous velocity until the next scheduled refresh, but force a
        // refresh as soon as the state moved too far from the last fresh evaluation (relative L2).
        bool fresh = !cache_dit || s < warm || ((s - warm) % fn == 0);
        if (cache_dit && cache_thr > 0.0f && !fresh && !x_fresh.empty()) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < x.size(); i++) {
                const double d = (double)x[i] - x_fresh[i];
                num += d * d;
                den += (double)x_fresh[i] * x_fresh[i];
            }
            const double rel = std::sqrt(num / std::max(1e-12, den));
            if (rel >= (double)cache_thr) fresh = true;
        }
        if (fresh) {
            if (!velocity_.run(x, condition, t, T, &v, err)) return false;
            x_fresh = x;
            if (s == 0) { write_f32("rf_v0", v); }
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += v[i] * dt;
        if (s == 0) { write_f32("rf_x1", x); }
    }
    mel->resize(x.size());
    for (size_t i = 0; i < x.size(); i++) (*mel)[i] = x[i] * k + b;
    return true;
}

} // namespace ds






















