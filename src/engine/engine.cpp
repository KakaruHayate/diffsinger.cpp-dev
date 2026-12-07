#include "engine/engine.h"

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

    if (!duration_.load(model_dir, backend_.get(), cfg_, err)) return false;
    model_dir_ = model_dir;
    return true;
}

bool Engine::run_duration(const DurationInputs& in, DurationOutputs* out, std::string* err) {
    return duration_.run(in, out, err);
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
