#include "engine/engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "common/log.h"
#include "diffsinger/diffsinger.h"

namespace ds {

namespace {
void gen_normal_noise(size_t n, uint32_t seed, std::vector<float>* out) {
    out->assign(n, 0.0f);
    uint64_t s0 = 0x9E3779B97F4A7C15ull ^ (uint64_t)seed;
    uint64_t s1 = 0xBF58476D1CE4E5B9ull ^ ((uint64_t)seed << 1);
    auto next = [&]() {
        uint64_t x = s0, y = s1;
        s0 = y;
        x ^= x << 23;
        s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
        return s1 + y;
    };
    for (size_t i = 0; i < n; i += 2) {
        const double u1 = ((next() >> 11) + 0.5) / 9007199254740992.0;
        const double u2 = ((next() >> 11) + 0.5) / 9007199254740992.0;
        const double r = std::sqrt(-2.0 * std::log(u1));
        (*out)[i] = (float)(r * std::cos(6.283185307179586 * u2));
        if (i + 1 < n) (*out)[i + 1] = (float)(r * std::sin(6.283185307179586 * u2));
    }
}
} // namespace

bool Engine::create(const std::string& model_dir, const ds_options& opts, std::string* err) {
    backend_kind_ = (opts.backend == DS_BACKEND_CPU) ? "cpu" : "auto";
    n_threads_    = opts.n_threads > 0 ? opts.n_threads : 16;

    Config cfg;
    if (!cfg.load(model_dir + "/model_config.json", err)) return false;
    cfg_ = cfg;

    backend_ = Backend::create(backend_kind_, n_threads_, err);
    if (!backend_) return false;

    // Modules are loaded lazily on first use: a render does not need the pitch model (or the
    // vocoder when only mel is requested), and the vocoder command should not pay for the
    // acoustic/variance weights. Presence is decided once from the model directory.
    model_dir_ = model_dir;
    auto has = [&](const char* f) {
        FILE* fp = std::fopen((model_dir + "/" + f).c_str(), "rb");
        if (fp) { std::fclose(fp); return true; }
        return false;
    };
    has_duration_ = has("linguistic.dur.gguf");
    has_vling_    = has("linguistic.var.gguf");
    has_pitch_    = has("pitch.gguf");
    has_variance_ = has("variance.gguf");
    has_acoustic_ = has("acoustic.gguf");
    has_vocoder_  = has("vocoder.gguf");
    return true;
}

bool Engine::ensure_duration(std::string* err) {
    if (duration_loaded_) return true;
    if (!has_duration_) { if (err) *err = "duration module not loaded"; return false; }
    if (!duration_.load(model_dir_, backend_.get(), cfg_, err)) return false;
    duration_loaded_ = true;
    return true;
}

bool Engine::ensure_vling(std::string* err) {
    if (vling_loaded_) return true;
    if (!has_vling_) { if (err) *err = "variance linguistic module not loaded"; return false; }
    if (!vling_.load(model_dir_, backend_.get(), cfg_, err)) return false;
    vling_loaded_ = true;
    return true;
}

bool Engine::ensure_pitch(std::string* err) {
    if (pitch_loaded_) return true;
    if (!has_pitch_) { if (err) *err = "pitch module not loaded"; return false; }
    if (!ensure_vling(err)) return false;
    if (!pitch_.load(model_dir_, backend_.get(), cfg_, err)) return false;
    pitch_loaded_ = true;
    return true;
}

bool Engine::ensure_variance(std::string* err) {
    if (variance_loaded_) return true;
    if (!has_variance_) { if (err) *err = "variance module not loaded"; return false; }
    if (!ensure_vling(err)) return false;
    if (!variance_.load(model_dir_, backend_.get(), cfg_, err)) return false;
    variance_loaded_ = true;
    return true;
}

bool Engine::ensure_acoustic(std::string* err) {
    if (acoustic_loaded_) return true;
    if (!has_acoustic_) { if (err) *err = "acoustic module not loaded"; return false; }
    if (!acoustic_.load(model_dir_, backend_.get(), cfg_, err)) return false;
    acoustic_loaded_ = true;
    return true;
}

bool Engine::ensure_vocoder(std::string* err) {
    if (vocoder_loaded_) return true;
    if (!has_vocoder_) { if (err) *err = "vocoder module not loaded"; return false; }
    if (!vocoder_.load(model_dir_, backend_.get(), cfg_, err)) return false;
    vocoder_loaded_ = true;
    return true;
}

bool Engine::run_duration(const DurationInputs& in, DurationOutputs* out, std::string* err) {
    if (!ensure_duration(err)) return false;
    return duration_.run(in, out, err);
}

bool Engine::run_acoustic(const AcousticInputs& in, float depth, int steps, const float* noise,
                          uint32_t seed, std::vector<float>* mel, int* n_frames, std::string* err) {
    if (!ensure_acoustic(err)) return false;
    if (depth <= 0.0f) depth = std::min(1.0f - cfg_.t_start, 0.6f);
    if (steps <= 0) steps = cfg_.acoustic_steps;
    const bool timing = getenv("DS_TIMING") != nullptr;
    auto t_c0 = std::chrono::steady_clock::now();
    std::vector<float> condition;
    int T = 0;
    if (!acoustic_.run_condition(in, &condition, &T, err)) return false;
    auto t_c1 = std::chrono::steady_clock::now();
    std::vector<float> aux;
    if (!acoustic_.run_aux(condition, T, &aux, err)) return false;
    auto t_a1 = std::chrono::steady_clock::now();
    if (timing) {
        std::printf("[timing] condition %.1f ms, aux %.1f ms (T=%d)\n",
                    std::chrono::duration<double, std::milli>(t_c1 - t_c0).count(),
                    std::chrono::duration<double, std::milli>(t_a1 - t_c1).count(), T);
    }
    const int M = cfg_.mel_bins;
    std::vector<float> nz((size_t)M * T, 0.0f);
    if (noise) {
        std::memcpy(nz.data(), noise, nz.size() * sizeof(float));
    } else {
        gen_normal_noise(nz.size(), seed, &nz);
    }
    bool cd_enable = cfg_.cache_dit_enable;
    int  cd_fn = std::max(1, cfg_.cache_dit_fn);
    int  cd_warm = std::max(0, cfg_.cache_dit_warmup);
    if (const char* cde = getenv("DS_CACHE_DIT")) {
        // DS_CACHE_DIT="fn[,warmup]" enables cache-dit with explicit parameters
        cd_enable = true;
        cd_fn = std::max(1, std::atoi(cde));
        const char* comma = std::strchr(cde, ',');
        cd_warm = comma ? std::max(0, std::atoi(comma + 1)) : 0;
    }
    float cd_thr = cfg_.cache_dit_threshold;
    if (const char* cdt = getenv("DS_CACHE_DIT_THR")) {
        if (getenv("DS_CACHE_DIT") == nullptr) cd_enable = true;
        cd_thr = (float)std::atof(cdt);
    }
    if (!std::getenv("DS_CACHE_DIT_THR")) cd_thr = 0.0f;   // threshold mode only via env override
    std::vector<float> out_mel;
    if (!acoustic_.run_reflow(condition, aux, nz, depth, steps, T, &out_mel, err,
                              cd_enable, cd_fn, cd_warm, cd_thr)) return false;
    if ((int)out_mel.size() != M * T) { if (err) *err = "mel size mismatch"; return false; }
    *mel = std::move(out_mel);
    *n_frames = T;
    return true;
}

bool Engine::run_pitch(const PitchInputs& in, const float* noise, uint32_t seed,
                       PitchOutputs* out, std::string* err) {
    if (!ensure_pitch(err)) return false;
    const int T = (int)in.pitch.size();
    const int Tph = (int)in.tokens.size();
    std::vector<float> enc;
    int n_enc = 0;
    if (!vling_.run(in.tokens, in.languages, in.ph_dur, &enc, &n_enc, err)) return false;
    PitchInputs local = in;
    local.enc_out = std::move(enc);
    const size_t n_noise = (size_t)cfg_.pitch_repeat_bins * T;
    if (noise) {
        local.noise.assign(noise, noise + n_noise);
    } else {
        gen_normal_noise(n_noise, seed, &local.noise);
    }
    (void)Tph;
    return pitch_.run(local, out, err);
}

bool Engine::run_variance(const VarianceInputs& in, const float* noise, uint32_t seed,
                          VarianceOutputs* out, std::string* err) {
    if (!ensure_variance(err)) return false;
    const int F = (int)cfg_.variance_prediction_list.size();
    if ((int)in.values.size() != F * (int)in.pitch.size() ||
        (int)in.retake.size() != in.values.size()) {
        if (err) *err = "variance values/retake size mismatch";
        return false;
    }
    const int T = (int)in.pitch.size();
    std::vector<float> enc;
    int n_enc = 0;
    if (!vling_.run(in.tokens, in.languages, in.ph_dur, &enc, &n_enc, err)) return false;
    VarianceInputs local = in;
    local.enc_out = std::move(enc);
    const size_t n_noise = (size_t)F * cfg_.variance_repeat_bins * T;
    if (noise) {
        local.noise.assign(noise, noise + n_noise);
    } else {
        gen_normal_noise(n_noise, seed, &local.noise);
    }
    return variance_.run(local, out, err);
}

bool Engine::render_mel(const RenderInputs& in, std::vector<float>* mel, int* n_frames,
                        int* n_mel_bins, std::string* err) {
    if (!ensure_duration(err)) return false;
    if (!ensure_variance(err)) return false;
    if (!ensure_acoustic(err)) return false;
    const bool timing = getenv("DS_TIMING") != nullptr;
    auto now = []() { return std::chrono::steady_clock::now(); };

    // 1) duration -> integer phoneme frames
    DurationInputs di;
    di.tokens = in.tokens;
    di.languages = in.languages;
    di.word_div = in.word_div;
    di.word_dur = in.word_dur;
    di.ph_midi = in.ph_midi;
    di.spk_embed = in.spk;
    DurationOutputs dur;
    auto t0 = now();
    if (!duration_.run(di, &dur, err)) return false;
    auto t1 = now();
    int T = 0;
    for (int f : dur.ph_dur_frames) T += f;
    // The duration model decides the realized frame count; when the caller's f0 curve was
    // sampled for a different budget, resample it linearly onto the realized frames.
    std::vector<float> f0((size_t)T), gender((size_t)T, 0.0f), velocity((size_t)T, 1.0f);
    if (T != in.n_frames) {
        if (timing) std::printf("[render] duration frames %d != requested %d, resampling f0\n",
                                T, in.n_frames);
        if (in.f0.empty() || in.n_frames <= 0) { if (err) *err = "f0 required for render"; return false; }
        for (int t = 0; t < T; t++) {
            const double src = (double)t * (in.n_frames - 1) / std::max(1, T - 1);
            const int i0 = (int)src;
            const int i1 = std::min(in.n_frames - 1, i0 + 1);
            const float a = (float)(src - i0);
            f0[t] = in.f0[i0] * (1.0f - a) + in.f0[i1] * a;
            if (!in.gender.empty()) gender[t] = in.gender[i0] * (1.0f - a) + in.gender[i1] * a;
            if (!in.velocity.empty()) velocity[t] = in.velocity[i0] * (1.0f - a) + in.velocity[i1] * a;
        }
    } else {
        f0.assign(in.f0.begin(), in.f0.begin() + T);
        if (!in.gender.empty()) gender.assign(in.gender.begin(), in.gender.begin() + T);
        if (!in.velocity.empty()) velocity.assign(in.velocity.begin(), in.velocity.begin() + T);
    }

    // 2) variance: condition on the caller's f0 curve (MIDI), regenerate all features
    std::vector<float> pitch((size_t)T);
    for (int t = 0; t < T; t++) pitch[t] = 69.0f + 12.0f * std::log2(std::max(1e-3f, in.f0[t]) / 440.0f);
    const int F = (int)cfg_.variance_prediction_list.size();
    VarianceInputs vi;
    vi.tokens = in.tokens;
    vi.languages = in.languages;
    vi.ph_dur = dur.ph_dur_frames;
    vi.pitch = pitch;
    vi.values.assign((size_t)F * T, 0.0f);
    vi.retake.assign((size_t)F * T, 1);
    vi.spk = in.spk;
    VarianceOutputs vout;
    auto t2 = now();
    if (!run_variance(vi, nullptr, in.seed, &vout, err)) return false;
    auto t3 = now();

    // 3) acoustic: aux mel + reflow, conditioned on the predicted variance curves
    AcousticInputs ai;
    ai.tokens = in.tokens;
    ai.languages = in.languages;
    ai.durations = dur.ph_dur_frames;
    ai.f0 = f0;
    for (int f = 0; f < F; f++) {
        const std::string& name = cfg_.variance_prediction_list[f];
        std::vector<float> curve(vout.pred.begin() + (size_t)f * T,
                                 vout.pred.begin() + (size_t)(f + 1) * T);
        if (name == "breathiness") ai.breathiness = curve;
        else if (name == "voicing") ai.voicing = curve;
        else if (name == "tension") ai.tension = curve;
    }
    if (ai.breathiness.empty()) ai.breathiness.assign(T, 0.0f);
    if (ai.voicing.empty()) ai.voicing.assign(T, 0.0f);
    if (ai.tension.empty()) ai.tension.assign(T, 0.0f);
    if (in.gender.empty()) ai.gender.assign(T, 0.0f);
    else ai.gender.assign(in.gender.begin(), in.gender.begin() + T);
    ai.velocity.assign(T, 1.0f);
    if (!in.velocity.empty()) ai.velocity.assign(in.velocity.begin(), in.velocity.begin() + T);
    ai.spk_embed.assign((size_t)cfg_.hidden_size * T, 0.0f);
    if (!in.spk.empty()) {
        for (int t = 0; t < T; t++)
            for (int c = 0; c < cfg_.hidden_size; c++)
                ai.spk_embed[(size_t)c * T + t] = in.spk.size() == 384 ? in.spk[c] : 0.0f;
    }
    auto t4 = now();
    // cache-dit override for the render path
    if (in.cache_dit_fn > 1) {
        cfg_.cache_dit_enable = true;
        cfg_.cache_dit_fn = in.cache_dit_fn;
        cfg_.cache_dit_warmup = 0;
    }
    if (!run_acoustic(ai, in.depth, in.steps, nullptr, in.seed + 1, mel, n_frames, err)) return false;
    auto t5 = now();
    if (timing) {
        std::printf("[render timing] duration %.1f ms, variance %.1f ms, acoustic %.1f ms, "
                    "total %.1f ms (T=%d)\n",
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t3 - t2).count(),
                    std::chrono::duration<double, std::milli>(t5 - t4).count(),
                    std::chrono::duration<double, std::milli>(t5 - t0).count(), T);
    }
    *n_mel_bins = cfg_.mel_bins;
    return true;
}

bool Engine::vocode(const std::vector<float>& mel, const std::vector<float>& f0, int n_frames,
                    std::vector<float>* wav, std::string* err) {
    if (!ensure_vocoder(err)) return false;
    if ((int)mel.size() != n_frames * cfg_.mel_bins) { if (err) *err = "mel size mismatch"; return false; }
    if ((int)f0.size() != n_frames) { if (err) *err = "f0 size mismatch"; return false; }
    // Chunking is opt-in only: it is faster neither on CPU nor on Vulkan and the boundary
    // cross-fade does not match the full pass closely enough (see docs/PERF.md).
    if (n_frames <= 512 || getenv("DS_VOCODER_CHUNK") == nullptr) {
        VocoderInputs in;
        in.mel = mel;
        in.f0 = f0;
        in.n_frames = n_frames;
        return vocoder_.run(in, wav, err);
    }
    // Chunked vocoding: long mel sequences make the im2col buffers huge and the CPU path
    // memory-bound. Process fixed-size chunks with an overlap and cross-fade them; the
    // receptive field is much smaller than the overlap so the result matches the full pass.
    int chunk = 256, ov = 64;
    if (const char* ck = getenv("DS_VOCODER_CHUNK")) {
        chunk = std::max(64, std::atoi(ck));
        const char* comma = std::strchr(ck, ',');
        ov = comma ? std::max(8, std::atoi(comma + 1)) : ov;
    }
    ov = std::min(ov, chunk / 2);
    const int M = cfg_.mel_bins;
    const int hop = cfg_.hop_size > 0 ? cfg_.hop_size : 512;
    std::vector<float> out((size_t)n_frames * hop, 0.0f);
    std::vector<char> written((size_t)n_frames, 0);
    for (int s = 0; s < n_frames; s += chunk - ov) {
        const int L = std::min(chunk, n_frames - s);
        VocoderInputs ci;
        ci.mel.assign(mel.begin() + (size_t)s * M, mel.begin() + (size_t)(s + L) * M);
        ci.f0.assign(f0.begin() + s, f0.begin() + s + L);
        ci.n_frames = L;
        std::vector<float> w;
        if (!vocoder_.run(ci, &w, err)) return false;
        for (int t = 0; t < L; t++) {
            const int g = s + t;
            const size_t base = (size_t)g * hop;
            if (written[(size_t)g]) {
                // cross-fade the overlap region
                const int j0 = t * hop;
                const double a0 = (double)j0 / (double)(ov * hop);
                for (int j = 0; j < hop; j++) {
                    const double a = std::min(1.0, a0 + (double)j / (double)(ov * hop));
                    out[base + j] = (float)(out[base + j] * (1.0 - a) + w[(size_t)t * hop + j] * a);
                }
            } else {
                for (int j = 0; j < hop; j++) out[base + j] = w[(size_t)t * hop + j];
                written[(size_t)g] = 1;
            }
        }
    }
    wav->assign(out.begin(), out.begin() + (size_t)n_frames * hop);
    return true;
}

} // namespace ds

// ---------------------------------------------------------------------------
// C ABI

struct ds_engine {
    ds::Engine impl;
};

extern "C" {

int ds_engine_create(const char* model_dir, const ds_options* opts, ds_engine** out) {
    if (!model_dir || !out) return 1;
    ds_options defaults = {};
    const ds_options* o = opts ? opts : &defaults;
    ds::g_verbose = o->verbose != 0;
    auto* e = new ds_engine();
    std::string err;
    if (!e->impl.create(model_dir, *o, &err)) {
        ds::set_last_error(err);
        delete e;
        return 1;
    }
    *out = e;
    return 0;
}

void ds_engine_destroy(ds_engine* engine) {
    delete engine;
}

int ds_run_duration(ds_engine* engine, const ds_duration_request* req, ds_duration_result* out) {
    if (!engine || !req || !out || !req->tokens || req->n_tokens <= 0) return 1;
    ds::DurationInputs in;
    in.tokens.assign(req->tokens, req->tokens + req->n_tokens);
    if (req->languages) in.languages.assign(req->languages, req->languages + req->n_tokens);
    if (req->word_div && req->n_words > 0) {
        in.word_div.assign(req->word_div, req->word_div + req->n_words);
        if (req->word_dur) in.word_dur.assign(req->word_dur, req->word_dur + req->n_words);
        else in.word_dur.assign(req->n_words, 10);
    } else {
        ds::set_last_error("word_div/word_dur required");
        return 1;
    }
    if (req->ph_midi) in.ph_midi.assign(req->ph_midi, req->ph_midi + req->n_tokens);
    else in.ph_midi.assign(req->n_tokens, 60);
    if (req->spk_embed) in.spk_embed.assign(req->spk_embed, req->spk_embed + 384);

    ds::DurationOutputs o;
    std::string err;
    if (!engine->impl.run_duration(in, &o, &err)) {
        ds::set_last_error(err);
        return 1;
    }
    out->n_tokens = req->n_tokens;
    out->ph_dur = (float*)std::malloc((size_t)req->n_tokens * sizeof(float));
    out->ph_dur_frames = (int32_t*)std::malloc((size_t)req->n_tokens * sizeof(int32_t));
    if (!out->ph_dur || !out->ph_dur_frames) {
        std::free(out->ph_dur); std::free(out->ph_dur_frames);
        out->ph_dur = nullptr; out->ph_dur_frames = nullptr;
        ds::set_last_error("out of memory");
        return 1;
    }
    std::memcpy(out->ph_dur, o.ph_dur.data(), (size_t)req->n_tokens * sizeof(float));
    std::memcpy(out->ph_dur_frames, o.ph_dur_frames.data(), (size_t)req->n_tokens * sizeof(int32_t));
    return 0;
}

int ds_run_acoustic(ds_engine* engine, const ds_acoustic_request* req, ds_acoustic_result* out) {
    if (!engine || !req || !out || !req->tokens || req->n_tokens <= 0 || !req->durations) return 1;
    ds::AcousticInputs in;
    in.tokens.assign(req->tokens, req->tokens + req->n_tokens);
    if (req->languages) in.languages.assign(req->languages, req->languages + req->n_tokens);
    in.durations.assign(req->durations, req->durations + req->n_tokens);
    const int T = req->n_frames;
    if (T <= 0 || !req->f0) { ds::set_last_error("n_frames/f0 required"); return 1; }
    auto assign_if = [&](const float* src, std::vector<float>* dst) {
        if (src) dst->assign(src, src + T); else dst->assign(T, 0.0f);
    };
    assign_if(req->f0, &in.f0);
    assign_if(req->breathiness, &in.breathiness);
    assign_if(req->voicing, &in.voicing);
    assign_if(req->tension, &in.tension);
    assign_if(req->gender, &in.gender);
    assign_if(req->velocity, &in.velocity);
    in.spk_embed.assign((size_t)384 * T, 0.0f);
    if (req->spk_embed) {
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 384; c++)
                in.spk_embed[(size_t)c * T + t] = req->spk_embed[(size_t)t * 384 + c];
    }
    std::vector<float> mel;
    int frames = 0;
    std::string err;
    if (!engine->impl.run_acoustic(in, req->depth, req->steps, req->noise, req->seed,
                                   &mel, &frames, &err)) {
        ds::set_last_error(err);
        return 1;
    }
    const int M = 128;
    out->n_frames = frames;
    out->n_mel_bins = M;
    out->mel = (float*)std::malloc((size_t)frames * M * sizeof(float));
    if (!out->mel) { ds::set_last_error("out of memory"); return 1; }
    std::memcpy(out->mel, mel.data(), (size_t)frames * M * sizeof(float));
    return 0;
}

void ds_acoustic_result_free(ds_acoustic_result* out) {
    if (!out) return;
    std::free(out->mel);
    out->mel = nullptr;
    out->n_frames = 0;
    out->n_mel_bins = 0;
}

int ds_run_pitch(ds_engine* engine, const ds_pitch_request* req, ds_pitch_result* out) {
    if (!engine || !req || !out || !req->tokens || req->n_tokens <= 0 || !req->ph_dur ||
        !req->note_midi || !req->note_dur || !req->pitch || req->n_frames <= 0) return 1;
    ds::PitchInputs in;
    const int Tph = req->n_tokens, T = req->n_frames, N = req->n_notes;
    in.tokens.assign(req->tokens, req->tokens + Tph);
    if (req->languages) in.languages.assign(req->languages, req->languages + Tph);
    in.ph_dur.assign(req->ph_dur, req->ph_dur + Tph);
    if (N > 0) {
        in.note_midi.assign(req->note_midi, req->note_midi + N);
        if (req->note_dur) in.note_dur.assign(req->note_dur, req->note_dur + N);
        if (req->note_rest) in.note_rest.assign(req->note_rest, req->note_rest + N);
        else in.note_rest.assign(N, 0);
    }
    in.pitch.assign(req->pitch, req->pitch + T);
    if (req->expr) in.expr.assign(req->expr, req->expr + T); else in.expr.assign(T, 1.0f);
    if (req->retake) in.retake.assign(req->retake, req->retake + T); else in.retake.assign(T, 1);
    if (req->spk) in.spk.assign(req->spk, req->spk + 384);
    ds::PitchOutputs o;
    std::string err;
    if (!engine->impl.run_pitch(in, req->noise, req->seed, &o, &err)) {
        ds::set_last_error(err);
        return 1;
    }
    out->n_frames = o.n_frames;
    out->pitch_pred = (float*)std::malloc((size_t)o.n_frames * sizeof(float));
    out->base_pitch = (float*)std::malloc((size_t)o.n_frames * sizeof(float));
    if (!out->pitch_pred || !out->base_pitch) {
        std::free(out->pitch_pred); std::free(out->base_pitch);
        out->pitch_pred = out->base_pitch = nullptr;
        ds::set_last_error("out of memory");
        return 1;
    }
    std::memcpy(out->pitch_pred, o.pitch_pred.data(), (size_t)o.n_frames * sizeof(float));
    std::memcpy(out->base_pitch, o.base_pitch.data(), (size_t)o.n_frames * sizeof(float));
    return 0;
}

void ds_pitch_result_free(ds_pitch_result* out) {
    if (!out) return;
    std::free(out->pitch_pred);
    std::free(out->base_pitch);
    out->pitch_pred = out->base_pitch = nullptr;
    out->n_frames = 0;
}

int ds_run_variance(ds_engine* engine, const ds_variance_request* req, ds_variance_result* out) {
    if (!engine || !req || !out || !req->tokens || req->n_tokens <= 0 || !req->ph_dur ||
        !req->pitch || req->n_frames <= 0) return 1;
    ds::VarianceInputs in;
    const int Tph = req->n_tokens, T = req->n_frames, F = req->n_features;
    in.tokens.assign(req->tokens, req->tokens + Tph);
    if (req->languages) in.languages.assign(req->languages, req->languages + Tph);
    in.ph_dur.assign(req->ph_dur, req->ph_dur + Tph);
    in.pitch.assign(req->pitch, req->pitch + T);
    in.values.assign((size_t)F * T, 0.0f);
    in.retake.assign((size_t)F * T, 1);
    if (req->values) std::memcpy(in.values.data(), req->values, in.values.size() * sizeof(float));
    if (req->retake) std::memcpy(in.retake.data(), req->retake, in.retake.size() * sizeof(int32_t));
    if (req->spk) in.spk.assign(req->spk, req->spk + 384);
    ds::VarianceOutputs o;
    std::string err;
    if (!engine->impl.run_variance(in, req->noise, req->seed, &o, &err)) {
        ds::set_last_error(err);
        return 1;
    }
    out->n_frames = o.n_frames;
    out->n_features = F;
    out->values = (float*)std::malloc((size_t)F * o.n_frames * sizeof(float));
    if (!out->values) { ds::set_last_error("out of memory"); return 1; }
    std::memcpy(out->values, o.pred.data(), (size_t)F * o.n_frames * sizeof(float));
    return 0;
}

void ds_variance_result_free(ds_variance_result* out) {
    if (!out) return;
    std::free(out->values);
    out->values = nullptr;
    out->n_features = 0;
    out->n_frames = 0;
}

int ds_run_render(ds_engine* engine, const ds_render_request* req, ds_render_result* out) {
    if (!engine || !req || !out || !req->tokens || req->n_tokens <= 0 || !req->word_div ||
        !req->word_dur || !req->f0 || req->n_frames <= 0) return 1;
    ds::RenderInputs in;
    in.tokens.assign(req->tokens, req->tokens + req->n_tokens);
    if (req->languages) in.languages.assign(req->languages, req->languages + req->n_tokens);
    in.word_div.assign(req->word_div, req->word_div + req->n_words);
    in.word_dur.assign(req->word_dur, req->word_dur + req->n_words);
    if (req->ph_midi) in.ph_midi.assign(req->ph_midi, req->ph_midi + req->n_tokens);
    else in.ph_midi.assign(req->n_tokens, 60);
    in.f0.assign(req->f0, req->f0 + req->n_frames);
    if (req->gender) in.gender.assign(req->gender, req->gender + req->n_frames);
    if (req->velocity) in.velocity.assign(req->velocity, req->velocity + req->n_frames);
    if (req->spk) in.spk.assign(req->spk, req->spk + 384);
    in.n_frames = req->n_frames;
    in.depth = req->depth;
    in.steps = req->steps;
    in.cache_dit_fn = req->cache_dit_fn;
    in.seed = req->seed;
    std::vector<float> mel;
    int frames = 0, bins = 0;
    std::string err;
    if (!engine->impl.render_mel(in, &mel, &frames, &bins, &err)) {
        ds::set_last_error(err);
        return 1;
    }
    out->n_frames = frames;
    out->n_mel_bins = bins;
    out->mel = (float*)std::malloc((size_t)frames * bins * sizeof(float));
    if (!out->mel) { ds::set_last_error("out of memory"); return 1; }
    std::memcpy(out->mel, mel.data(), (size_t)frames * bins * sizeof(float));
    return 0;
}

void ds_render_result_free(ds_render_result* out) {
    if (!out) return;
    std::free(out->mel);
    out->mel = nullptr;
    out->n_frames = 0;
    out->n_mel_bins = 0;
}

int ds_run_vocoder(ds_engine* engine, const ds_vocoder_request* req, ds_vocoder_result* out) {
    if (!engine || !req || !out || !req->mel || req->n_frames <= 0) return 1;
    std::vector<float> mel(req->mel, req->mel + (size_t)req->n_frames * req->n_mel_bins);
    std::vector<float> f0;
    if (req->f0) f0.assign(req->f0, req->f0 + req->n_frames);
    std::vector<float> wav;
    std::string err;
    if (!engine->impl.vocode(mel, f0, req->n_frames, &wav, &err)) {
        ds::set_last_error(err);
        return 1;
    }
    out->n_samples = (int)wav.size();
    out->wav = (float*)std::malloc(wav.size() * sizeof(float));
    if (!out->wav) { ds::set_last_error("out of memory"); return 1; }
    std::memcpy(out->wav, wav.data(), wav.size() * sizeof(float));
    return 0;
}

void ds_vocoder_result_free(ds_vocoder_result* out) {
    if (!out) return;
    std::free(out->wav);
    out->wav = nullptr;
    out->n_samples = 0;
}

void ds_duration_result_free(ds_duration_result* out) {
    if (!out) return;
    std::free(out->ph_dur);
    std::free(out->ph_dur_frames);
    out->ph_dur = nullptr;
    out->ph_dur_frames = nullptr;
    out->n_tokens = 0;
}

const char* ds_last_error(void) {
    return ds::last_error();
}

const char* ds_version(void) {
    return "0.1.0-m1";
}

} // extern "C"




