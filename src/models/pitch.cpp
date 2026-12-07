#include "models/pitch.h"

#include <algorithm>
#include <cmath>

#include "models/graph_common.h"

namespace ds {
namespace {
constexpr float LN_EPS_ENC  = 1e-12f;
constexpr float LN_EPS_MISC = 1e-5f;
constexpr float PI_F        = 3.14159265358979323846f;

// SinusoidalSmoothingConv1d: sin(linspace(0,1,K)*pi)/sum, padding='same' with replicate edges.
void smooth_curve(const std::vector<float>& x, int kernel, std::vector<float>* y) {
    const int T = (int)x.size();
    const int pad = kernel / 2;
    std::vector<float> w(kernel);
    float sum = 0.0f;
    for (int i = 0; i < kernel; i++) {
        const float t = kernel > 1 ? (float)i / (float)(kernel - 1) : 0.0f;
        w[i] = std::sin(t * PI_F);
        sum += w[i];
    }
    for (int i = 0; i < kernel; i++) w[i] /= sum;
    y->assign(T, 0.0f);
    for (int t = 0; t < T; t++) {
        float acc = 0.0f;
        for (int k = 0; k < kernel; k++) {
            int src = t + k - pad;
            src = std::min(T - 1, std::max(0, src));
            acc += w[k] * x[src];
        }
        (*y)[t] = acc;
    }
}
} // namespace

bool PitchStage::load(const std::string& model_dir, Backend* backend, const Config& cfg,
                      std::string* err) {
    backend_ = backend;
    cfg_     = cfg;
    mod_ = ModuleFile::load(model_dir + "/pitch.gguf", backend->handle(), backend->buft(), err);
    if (!mod_) return false;
    LynxNet2Config vc;
    vc.in_dims = cfg_.pitch_repeat_bins;
    vc.n_feats = 1;
    vc.num_channels = 512;
    vc.num_layers = 6;
    vc.kernel = 31;
    vc.hidden = cfg_.hidden_size;
    vc.glu = "softsign";
    vc.conditioner_cache = true;
    if (!velocity_.load(mod_.get(), "pitch_predictor.velocity_fn", vc, backend, err)) return false;
    ggml_tensor* te = mod_->get("pitch_retake_embed.weight");
    if (!te) { if (err) *err = "missing pitch_retake_embed.weight"; return false; }
    retake_embed_.resize((size_t)2 * cfg_.hidden_size);
    ggml_backend_tensor_get(te, retake_embed_.data(), 0, retake_embed_.size() * sizeof(float));
    return true;
}

bool PitchStage::run_melody(const std::vector<float>& note_midi,
                            const std::vector<int32_t>& note_rest,
                            const std::vector<int32_t>& note_dur, std::vector<float>* melody,
                            std::string* err) {
    const int N  = (int)note_midi.size();
    const int Cm = cfg_.melody_hidden;
    const int Cout = cfg_.hidden_size;
    if (N <= 0 || (int)note_dur.size() != N) { if (err) *err = "invalid note inputs"; return false; }

    std::vector<float> midi_scaled(N), dur_log(N), keep(N), nonpad(N), keymask(N, 0.0f);
    std::vector<int32_t> pos(N);
    for (int i = 0; i < N; i++) {
        midi_scaled[i] = cfg_.use_variance_scaling ? note_midi[i] / 128.0f : note_midi[i];
        dur_log[i] = cfg_.use_variance_scaling ? std::log1p((float)note_dur[i]) : (float)note_dur[i];
        keep[i] = note_rest.empty() ? 1.0f : (note_rest[i] ? 0.0f : 1.0f);
        nonpad[i] = note_midi[i] >= 0.0f ? 1.0f : 0.0f;
        if (note_midi[i] < 0.0f) keymask[i] = -INFINITY;
        pos[i] = i;
    }

    ggml_init_params ip = { 256ull * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) { if (err) *err = "ggml_init failed"; return false; }
    GraphCtx c; c.ctx = ctx; c.mod = mod_.get(); c.cfg = &cfg_; c.prefix = "";
    auto t1i = [&](const char* nm, int n) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        ggml_set_name(t, nm); ggml_set_input(t); return t;
    };
    auto t2f = [&](const char* nm, int n0, int n1) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, nm); ggml_set_input(t); return t;
    };
    ggml_tensor* i_midi = t2f("note_midi", 1, N);
    ggml_tensor* i_dur  = t2f("note_dur", 1, N);
    ggml_tensor* i_keep = t2f("keep", 1, N);
    ggml_tensor* i_np   = t2f("nonpad", 1, N);
    ggml_tensor* i_key  = t2f("keymask", N, 1);
    ggml_tensor* i_pos  = t1i("pos", N);
    ggml_tensor* i_zero = t2f("zero", Cm, 1);

    ggml_tensor* me = g_linear(c, "melody_encoder.note_midi_embed", i_midi, err);
    if (!me) { ggml_free(ctx); return false; }
    me = ggml_mul(ctx, me, i_keep);
    ggml_tensor* de = g_linear(c, "melody_encoder.note_dur_embed", i_dur, err);
    if (!de) { ggml_free(ctx); return false; }
    ggml_tensor* x = ggml_mul(ctx, ggml_add(ctx, ggml_scale(ctx, me, std::sqrt((float)Cm)), de), i_np);
    for (int l = 0; l < cfg_.melody_layers; l++) {
        const std::string lp = "melody_encoder.encoder.layers." + std::to_string(l);
        ggml_tensor* h = x;
        ggml_tensor* n = g_layernorm(c, x, lp + ".op.layer_norm1", LN_EPS_ENC, err);
        if (!n) { ggml_free(ctx); return false; }
        ggml_tensor* a = g_enc_attention(c, n, i_pos, i_key, "melody_encoder.encoder.layers.", l,
                                         Cm, cfg_.num_heads, cfg_.rope_theta, err);
        if (!a) { ggml_free(ctx); return false; }
        x = ggml_mul(ctx, ggml_add(ctx, h, a), i_np);
        h = x;
        n = g_layernorm(c, x, lp + ".op.layer_norm2", LN_EPS_ENC, err);
        if (!n) { ggml_free(ctx); return false; }
        ggml_tensor* f = g_enc_ffn(c, n, i_zero, "melody_encoder.encoder.layers.", l, Cm,
                                   cfg_.enc_ffn_kernel, err);
        if (!f) { ggml_free(ctx); return false; }
        x = ggml_mul(ctx, ggml_add(ctx, h, f), i_np);
    }
    ggml_tensor* y = g_layernorm(c, x, "melody_encoder.encoder.layer_norm", LN_EPS_MISC, err);
    if (!y) { ggml_free(ctx); return false; }
    y = ggml_mul(ctx, y, i_np);
    y = g_linear(c, "melody_encoder.out_proj", y, err);
    if (!y) { ggml_free(ctx); return false; }
    ggml_set_name(y, "melody");
    ggml_set_output(y);

    std::vector<float> zeros((size_t)Cm, 0.0f);
    const char* dump_dir = getenv("DS_PITCH_DUMP");
    std::vector<std::pair<std::string, ggml_tensor*>> dumps;
    if (dump_dir) { ggml_set_output(y); dumps.emplace_back("melody", y); }
    GraphFeeds feeds = {
        {i_midi, {midi_scaled.data(), N * 4}},
        {i_dur, {dur_log.data(), N * 4}},
        {i_keep, {keep.data(), N * 4}},
        {i_np, {nonpad.data(), N * 4}},
        {i_key, {keymask.data(), N * 4}},
        {i_pos, {pos.data(), N * 4}},
        {i_zero, {zeros.data(), Cm * 4}},
    };
    (void)Cout;
    const bool ok = g_run_graph(backend_, ctx, y, melody, feeds, "melody", err, &dumps, dump_dir);
    ggml_free(ctx);
    return ok;
}

bool PitchStage::run(const PitchInputs& in, PitchOutputs* out, std::string* err) {
    const int C  = cfg_.hidden_size;
    const int T  = (int)in.pitch.size();
    const int Tph = (int)in.tokens.size();
    const int R  = cfg_.pitch_repeat_bins;
    if (T <= 0 || Tph <= 0) { if (err) *err = "empty pitch inputs"; return false; }
    if ((int)in.enc_out.size() != (size_t)C * Tph) { if (err) *err = "enc_out size mismatch"; return false; }
    if ((int)in.noise.size() != (size_t)R * T) { if (err) *err = "noise size mismatch"; return false; }

    // mel2ph / mel2note
    std::vector<int32_t> ph_dur_masked(Tph);
    for (int i = 0; i < Tph; i++) ph_dur_masked[i] = in.tokens[i] ? in.ph_dur[i] : 0;
    std::vector<int32_t> mel2ph, mel2note;
    g_mel2x(ph_dur_masked, T, &mel2ph);
    g_mel2x(in.note_dur, T, &mel2note);

    // melody encoder
    std::vector<float> melody;
    if (!run_melody(in.note_midi, in.note_rest, in.note_dur, &melody, err)) return false;

    // frame-level MIDI + smoothed base pitch
    std::vector<float> frame_midi(T);
    const int N = (int)in.note_midi.size();
    for (int t = 0; t < T; t++) {
        const int idx = mel2note[t];
        frame_midi[t] = (idx >= 1 && idx <= N) ? in.note_midi[idx - 1] : 0.0f;
    }
    const int smooth_k = std::max(1, (int)std::lround(cfg_.midi_smooth_width * cfg_.sample_rate /
                                                     (double)cfg_.hop_size));
    std::vector<float> base_pitch;
    smooth_curve(frame_midi, smooth_k, &base_pitch);

    // retake embedding (expr mix) and pitch delta
    std::vector<float> retake_emb((size_t)C * T, 0.0f), delta(1 * T, 0.0f), ref_delta(T);
    std::vector<int32_t> retake_f(T);
    const float retake_scale = cfg_.use_variance_scaling ? 1.0f / 12.0f : 1.0f;
    for (int t = 0; t < T; t++) {
        const int rt = in.retake.empty() ? 1 : in.retake[t];
        const float ex = in.expr.empty() ? 1.0f : in.expr[t];
        const float w = ex * (float)rt;
        for (int cc = 0; cc < C; cc++) {
            retake_emb[(size_t)t * C + cc] =
                w * retake_embed_[(size_t)C + cc] + (1.0f - w) * retake_embed_[(size_t)cc];
        }
        ref_delta[t] = in.pitch[t] - base_pitch[t];
        delta[t] = ref_delta[t] * (rt ? 0.0f : 1.0f) * retake_scale;
        retake_f[t] = rt ? 1 : 0;
    }

    if (const char* dd = getenv("DS_PITCH_DUMP")) {
        auto wr = [&](const char* nm, const void* p, size_t nbytes) {
            std::string path = std::string(dd) + "/" + nm;
            FILE* fp = std::fopen(path.c_str(), "wb");
            if (fp) { std::fwrite(p, 1, nbytes, fp); std::fclose(fp); }
        };
        wr("host_base_pitch.f32", base_pitch.data(), base_pitch.size() * 4);
        wr("host_retake.f32", retake_f.data(), retake_f.size() * 4);
        wr("host_ref_delta.f32", ref_delta.data(), ref_delta.size() * 4);
        wr("host_retake_emb.f32", retake_emb.data(), retake_emb.size() * 4);
        wr("host_delta.f32", delta.data(), delta.size() * 4);
        (void)wr;
    }

    // preprocess graph -> pitch_cond
    std::vector<float> pitch_cond;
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
        ggml_tensor* i_enc     = t2f("enc_out", C, Tph);
        ggml_tensor* i_melody  = t2f("melody", C, N);
        ggml_tensor* i_mel2ph  = t1i("mel2ph", T);
        ggml_tensor* i_mel2note= t1i("mel2note", T);
        ggml_tensor* i_remb    = t2f("retake_emb", C, T);
        ggml_tensor* i_delta   = t2f("delta", 1, T);
        ggml_tensor* i_spk     = t2f("spk", C, 1);
        ggml_tensor* i_zero    = t2f("zero", C, 1);

        ggml_tensor* enc_pad = ggml_concat(ctx, i_zero, i_enc, 1);
        ggml_tensor* mel_pad = ggml_concat(ctx, i_zero, i_melody, 1);
        ggml_tensor* cond = ggml_get_rows(ctx, enc_pad, i_mel2ph);
        ggml_tensor* cond_mel = ggml_add(ctx, cond, ggml_get_rows(ctx, mel_pad, i_mel2note));
        cond = cond_mel;
        cond = ggml_add(ctx, cond, i_remb);
        ggml_tensor* de = g_linear(c, "delta_pitch_embed", i_delta, err);
        if (!de) { ggml_free(ctx); return false; }
        cond = ggml_add(ctx, cond, de);
        cond = ggml_add(ctx, cond, i_spk);
        const char* dump_dir = getenv("DS_PITCH_DUMP");
        std::vector<std::pair<std::string, ggml_tensor*>> dumps;
        if (dump_dir) {
            ggml_set_output(cond_mel); dumps.emplace_back("cond_mel", cond_mel);
            ggml_set_output(de); dumps.emplace_back("delta_emb", de);
        }
        ggml_set_name(cond, "pitch_cond");
        ggml_set_output(cond);

        std::vector<float> zeros((size_t)C, 0.0f);
        std::vector<float> spk = in.spk;
        spk.resize((size_t)C, 0.0f);
        GraphFeeds feeds = {
            {i_enc, {in.enc_out.data(), in.enc_out.size() * 4}},
            {i_melody, {melody.data(), melody.size() * 4}},
            {i_mel2ph, {mel2ph.data(), T * 4}},
            {i_mel2note, {mel2note.data(), T * 4}},
            {i_remb, {retake_emb.data(), retake_emb.size() * 4}},
            {i_delta, {delta.data(), T * 4}},
            {i_spk, {spk.data(), C * 4}},
            {i_zero, {zeros.data(), C * 4}},
        };
        if (!g_run_graph(backend_, ctx, cond, &pitch_cond, feeds, "pitch-cond", err, &dumps, dump_dir)) {
            ggml_free(ctx);
            return false;
        }
        ggml_free(ctx);
    }

    // rectified-flow sampling with inpainting for non-retake frames
    const float k = (cfg_.pitch_norm_max - cfg_.pitch_norm_min) / 2.0f;
    const float m = (cfg_.pitch_norm_max + cfg_.pitch_norm_min) / 2.0f;
    int steps = std::max(1, cfg_.pitch_steps);
    if (const char* se = getenv("DS_PITCH_STEPS")) steps = std::max(1, std::atoi(se));
    const float dt = 1.0f / (float)steps;
    std::vector<float> x = in.noise;
    std::vector<float> ref_norm(T);
    for (int t = 0; t < T; t++) ref_norm[t] = (ref_delta[t] - m) / k;
    std::vector<float> v((size_t)R * T);
    for (int s = 0; s < steps; s++) {
        const float t = (float)s * dt;
        if (!velocity_.run(x, pitch_cond, t * cfg_.time_scale_factor, T, &v, err)) return false;
        for (size_t i = 0; i < x.size(); i++) x[i] += v[i] * dt;
        const float t_next = std::min(t + dt, 1.0f);
        for (int t2 = 0; t2 < T; t2++) {
            if (retake_f[t2]) continue;
            const float path = ref_norm[t2] * t_next;
            for (int r = 0; r < R; r++) {
                const size_t i = (size_t)t2 * R + r;
                x[i] = path + in.noise[i] * (1.0f - t_next);
            }
        }
    }
    std::vector<float> pitch_pred(T);
    for (int t = 0; t < T; t++) {
        float acc = 0.0f;
        for (int r = 0; r < R; r++) acc += x[(size_t)t * R + r];
        float y = acc / (float)R * k + m;
        if (!retake_f[t]) y = ref_delta[t];
        y = std::min(cfg_.pitch_clip_max, std::max(cfg_.pitch_clip_min, y));
        pitch_pred[t] = y + base_pitch[t];
    }

    if (const char* dd = getenv("DS_PITCH_DUMP")) {
        std::string path = std::string(dd) + "/pitch_pred.f32";
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (fp) { std::fwrite(pitch_pred.data(), sizeof(float), pitch_pred.size(), fp); std::fclose(fp); }
    }
    out->pitch_pred = std::move(pitch_pred);
    out->pitch_cond = std::move(pitch_cond);
    out->base_pitch = std::move(base_pitch);
    out->ref_delta  = std::move(ref_delta);
    out->retake_f   = std::move(retake_f);
    out->n_frames   = T;
    return true;
}

} // namespace ds





