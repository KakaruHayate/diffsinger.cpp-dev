#include "engine/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "common/log.h"
#include "diffsinger/diffsinger.h"

namespace ds {

bool Engine::create(const std::string& model_dir, const ds_options& opts, std::string* err) {
    backend_kind_ = (opts.backend == DS_BACKEND_CPU) ? "cpu" : "auto";
    n_threads_    = opts.n_threads > 0 ? opts.n_threads : 16;

    Config cfg;
    if (!cfg.load(model_dir + "/model_config.json", err)) return false;
    cfg_ = cfg;

    backend_ = Backend::create(backend_kind_, n_threads_, err);
    if (!backend_) return false;

    {
        FILE* f = std::fopen((model_dir + "/linguistic.dur.gguf").c_str(), "rb");
        if (f) {
            std::fclose(f);
            if (!duration_.load(model_dir, backend_.get(), cfg_, err)) return false;
            has_duration_ = true;
        }
    }
    {
        FILE* f = std::fopen((model_dir + "/acoustic.gguf").c_str(), "rb");
        if (f) {
            std::fclose(f);
            if (!acoustic_.load(model_dir, backend_.get(), cfg_, err)) return false;
            has_acoustic_ = true;
        }
    }
    model_dir_ = model_dir;
    return true;
}

bool Engine::run_duration(const DurationInputs& in, DurationOutputs* out, std::string* err) {
    if (!has_duration_) { if (err) *err = "duration module not loaded"; return false; }
    return duration_.run(in, out, err);
}

bool Engine::run_acoustic(const AcousticInputs& in, float depth, int steps, const float* noise,
                          uint32_t seed, std::vector<float>* mel, int* n_frames, std::string* err) {
    if (!has_acoustic_) { if (err) *err = "acoustic module not loaded"; return false; }
    if (depth <= 0.0f) depth = std::min(1.0f - cfg_.t_start, 0.6f);
    if (steps <= 0) steps = cfg_.acoustic_steps;
    std::vector<float> condition;
    int T = 0;
    if (!acoustic_.run_condition(in, &condition, &T, err)) return false;
    std::vector<float> aux;
    if (!acoustic_.run_aux(condition, T, &aux, err)) return false;
    const int M = cfg_.mel_bins;
    std::vector<float> nz((size_t)M * T, 0.0f);
    if (noise) {
        std::memcpy(nz.data(), noise, nz.size() * sizeof(float));
    } else {
        // xorshift128+ + Box-Muller deterministic noise
        uint64_t s0 = 0x9E3779B97F4A7C15ull ^ (uint64_t)seed;
        uint64_t s1 = 0xBF58476D1CE4E5B9ull ^ ((uint64_t)seed << 1);
        auto next = [&]() {
            uint64_t x = s0, y = s1;
            s0 = y;
            x ^= x << 23;
            s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
            return s1 + y;
        };
        for (size_t i = 0; i < nz.size(); i += 2) {
            const double u1 = ((next() >> 11) + 0.5) / 9007199254740992.0;
            const double u2 = ((next() >> 11) + 0.5) / 9007199254740992.0;
            const double r = std::sqrt(-2.0 * std::log(u1));
            nz[i] = (float)(r * std::cos(6.283185307179586 * u2));
            if (i + 1 < nz.size()) nz[i + 1] = (float)(r * std::sin(6.283185307179586 * u2));
        }
    }
    std::vector<float> out_mel;
    if (!acoustic_.run_reflow(condition, aux, nz, depth, steps, T, &out_mel, err)) return false;
    if ((int)out_mel.size() != M * T) { if (err) *err = "mel size mismatch"; return false; }
    *mel = std::move(out_mel);
    *n_frames = T;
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



