#include "models/variance.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "models/graph_common.h"

namespace ds {
namespace {
constexpr float LN_EPS_ENC  = 1e-12f;

float feature_scale(const std::string& name, bool scaled) {
    if (!scaled) return 1.0f;
    if (name == "energy" || name == "breathiness" || name == "voicing") return 1.0f / 96.0f;
    if (name == "tension") return 0.1f;
    return 1.0f;
}
} // namespace

bool VarianceStage::load(const std::string& model_dir, Backend* backend, const Config& cfg,
                         std::string* err) {
    backend_ = backend;
    cfg_     = cfg;
    mod_ = ModuleFile::load(model_dir + "/variance.gguf", backend->handle(), backend->buft(), err);
    if (!mod_) return false;
    LynxNet2Config vc;
    vc.in_dims = cfg_.variance_repeat_bins;
    vc.n_feats = std::max(1, (int)cfg_.variance_prediction_list.size());
    vc.num_channels = 384;
    vc.num_layers = 6;
    vc.kernel = 31;
    vc.hidden = cfg_.hidden_size;
    vc.glu = "softsign";
    vc.conditioner_cache = true;
    if (!velocity_.load(mod_.get(), "variance_predictor.velocity_fn", vc, backend, err)) return false;
    return true;
}

bool VarianceStage::run(const VarianceInputs& in, VarianceOutputs* out, std::string* err) {
    const bool timing = getenv("DS_TIMING") != nullptr;
    auto t0 = std::chrono::steady_clock::now();
    const int C  = cfg_.hidden_size;
    const int T  = (int)in.pitch.size();
    const int Tph = (int)in.tokens.size();
    const int F  = (int)cfg_.variance_prediction_list.size();
    const int R  = cfg_.variance_repeat_bins;
    if (T <= 0 || F <= 0) { if (err) *err = "invalid variance inputs"; return false; }
    if ((int)in.enc_out.size() != (size_t)C * Tph) { if (err) *err = "enc_out size mismatch"; return false; }
    if ((int)in.noise.size() != (size_t)F * R * T) { if (err) *err = "noise size mismatch"; return false; }

    std::vector<int32_t> ph_dur_masked(Tph);
    for (int i = 0; i < Tph; i++) ph_dur_masked[i] = in.tokens[i] ? in.ph_dur[i] : 0;
    std::vector<int32_t> mel2ph;
    g_mel2x(ph_dur_masked, T, &mel2ph);

    // -------- preprocessing graph: variance_cond --------
    std::vector<float> var_cond;
    {
        ggml_init_params ip = { 256ull * 1024 * 1024, nullptr, true };
        ggml_context* ctx = ggml_init(ip);
        if (!ctx) { if (err) *err = "ggml_init failed"; return false; }
        GraphCtx c; c.ctx = ctx; c.mod = mod_.get(); c.cfg = &cfg_; c.prefix = "";
        auto t2f = [&](const char* nm, int n0, int n1) {
            ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
            ggml_set_name(t, nm); ggml_set_input(t); return t;
        };
        auto t1i = [&](const char* nm, int n) {
            ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
            ggml_set_name(t, nm); ggml_set_input(t); return t;
        };
        ggml_tensor* i_enc  = t2f("enc_out", C, Tph);
        ggml_tensor* i_mel2 = t1i("mel2ph", T);
        ggml_tensor* i_pitch = t2f("pitch", 1, T);
        ggml_tensor* i_spk  = t2f("spk", C, 1);
        ggml_tensor* i_zero = t2f("zero", C, 1);
        std::vector<ggml_tensor*> i_val(F), i_mask(F);
        for (int f = 0; f < F; f++) {
            i_val[f] = t2f(("value" + std::to_string(f)).c_str(), 1, T);
            i_mask[f] = t2f(("mask" + std::to_string(f)).c_str(), 1, T);
        }

        ggml_tensor* cond = ggml_get_rows(ctx, ggml_concat(ctx, i_zero, i_enc, 1), i_mel2);
        cond = ggml_add(ctx, cond, i_spk);
        cond = ggml_add(ctx, cond, g_linear(c, "pitch_embed", i_pitch, err));
        for (int f = 0; f < F; f++) {
            const std::string& name = cfg_.variance_prediction_list[f];
            ggml_tensor* e = g_linear(c, "variance_embeds." + name, i_val[f], err);
            if (!e) { ggml_free(ctx); return false; }
            e = ggml_mul(ctx, e, i_mask[f]);
            cond = ggml_add(ctx, cond, e);
        }
        ggml_set_name(cond, "variance_cond");
        ggml_set_output(cond);

        std::vector<float> zeros((size_t)C, 0.0f);
        std::vector<float> spk = in.spk;
        spk.resize((size_t)C, 0.0f);
        std::vector<float> pitch_scaled(T);
        for (int t = 0; t < T; t++) pitch_scaled[t] = in.pitch[t] * (cfg_.use_variance_scaling ? 1.0f / 12.0f : 1.0f);
        std::vector<std::vector<float>> vals(F), masks(F);
        for (int f = 0; f < F; f++) {
            const float sc = feature_scale(cfg_.variance_prediction_list[f], cfg_.use_variance_scaling);
            vals[f].resize(T); masks[f].resize(T);
            for (int t = 0; t < T; t++) {
                vals[f][t] = in.values[(size_t)f * T + t] * sc;
                masks[f][t] = in.retake[(size_t)f * T + t] ? 0.0f : 1.0f;
            }
        }
        GraphFeeds feeds = {
            {i_enc, {in.enc_out.data(), in.enc_out.size() * 4}},
            {i_mel2, {mel2ph.data(), T * 4}},
            {i_pitch, {pitch_scaled.data(), T * 4}},
            {i_spk, {spk.data(), C * 4}},
            {i_zero, {zeros.data(), C * 4}},
        };
        for (int f = 0; f < F; f++) {
            feeds.push_back({i_val[f], {vals[f].data(), T * 4}});
            feeds.push_back({i_mask[f], {masks[f].data(), T * 4}});
        }
        if (!g_run_graph(backend_, ctx, cond, &var_cond, feeds, "variance-cond", err)) {
            ggml_free(ctx);
            return false;
        }
        if (const char* vd = getenv("DS_VAR_DUMP")) {
            std::string path = std::string(vd) + "/var_cond.f32";
            FILE* fp = std::fopen(path.c_str(), "wb");
            if (fp) { std::fwrite(var_cond.data(), sizeof(float), var_cond.size(), fp); std::fclose(fp); }
        }
        ggml_free(ctx);
    }

    auto t1 = std::chrono::steady_clock::now();
    // -------- rectified-flow sampling (no inpaint; retake masks only the conditioning) --------
    const int steps = std::max(1, cfg_.variance_steps);
    const float dt = 1.0f / (float)steps;
    std::vector<float> x = in.noise;
    std::vector<float> v(x.size());
    for (int s = 0; s < steps; s++) {
        const float t = (float)s * dt;
        if (!velocity_.run(x, var_cond, t * cfg_.time_scale_factor, T, &v, err)) return false;
        for (size_t i = 0; i < x.size(); i++) x[i] += v[i] * dt;
    }

    // denormalise per feature, average bins, clamp, then blend retake frames with input values
    out->pred.assign((size_t)F * T, 0.0f);
    for (int f = 0; f < F; f++) {
        const float vmin = (int)cfg_.variance_range_min.size() > f ? cfg_.variance_range_min[f] : -1.0f;
        const float vmax = (int)cfg_.variance_range_max.size() > f ? cfg_.variance_range_max[f] : 1.0f;
        const float d = (vmax - vmin) / 2.0f;
        const float m = (vmax + vmin) / 2.0f;
        const float cmin = (int)cfg_.variance_clip_min.size() > f ? cfg_.variance_clip_min[f] : -1e9f;
        const float cmax = (int)cfg_.variance_clip_max.size() > f ? cfg_.variance_clip_max[f] : 1e9f;
        for (int t = 0; t < T; t++) {
            float acc = 0.0f;
            for (int r = 0; r < R; r++) {
                acc += x[(size_t)t * (F * R) + (f * R + r)];
            }
            float val = acc / (float)R * d + m;
            val = std::min(cmax, std::max(cmin, val));
            if (!in.retake[(size_t)f * T + t]) val = in.values[(size_t)f * T + t];
            out->pred[(size_t)f * T + t] = val;
        }
    }
    if (timing) {
        auto t2 = std::chrono::steady_clock::now();
        std::printf("[variance timing] preprocess %.1f ms, reflow %.1f ms\n",
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
    out->var_cond = std::move(var_cond);
    out->n_frames = T;
    return true;
}

} // namespace ds
