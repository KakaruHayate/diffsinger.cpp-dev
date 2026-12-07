// diffsinger-cli: inspect / duration / bench (M1)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "common/log.h"
#include "diffsinger/diffsinger.h"
#include "nlohmann/json.hpp"

namespace {

struct Case {
    int32_t n_tokens = 0;
    int32_t n_words = 0;
    std::vector<int32_t> tokens, languages, word_div, word_dur, ph_midi;
    std::vector<float> spk;  // 384
};

bool read_case(const std::string& path, Case* c) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    auto rd = [&](void* p, size_t n) { return (bool)f.read((char*)p, (std::streamsize)n); };
    if (!rd(&c->n_tokens, 4) || !rd(&c->n_words, 4)) return false;
    c->tokens.resize(c->n_tokens);
    c->languages.resize(c->n_tokens);
    c->ph_midi.resize(c->n_tokens);
    c->word_div.resize(c->n_words);
    c->word_dur.resize(c->n_words);
    if (!rd(c->tokens.data(), c->n_tokens * 4)) return false;
    if (!rd(c->languages.data(), c->n_tokens * 4)) return false;
    if (!rd(c->word_div.data(), c->n_words * 4)) return false;
    if (!rd(c->word_dur.data(), c->n_words * 4)) return false;
    if (!rd(c->ph_midi.data(), c->n_tokens * 4)) return false;
    c->spk.resize(384);
    if (!rd(c->spk.data(), 384 * 4)) return false;
    return true;
}

struct AcousticCase {
    int32_t n_tokens = 0, n_frames = 0;
    std::vector<int32_t> tokens, languages, durations;
    std::vector<float> f0, br, vc, tn, gender, velocity, spk;  // spk row-major [T,384]
};

bool read_acoustic_case(const std::string& path, AcousticCase* c) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    auto rd = [&](void* p, size_t n) { return (bool)f.read((char*)p, (std::streamsize)n); };
    if (!rd(&c->n_tokens, 4) || !rd(&c->n_frames, 4)) return false;
    const int Tph = c->n_tokens, T = c->n_frames;
    c->tokens.resize(Tph); c->languages.resize(Tph); c->durations.resize(Tph);
    if (!rd(c->tokens.data(), Tph * 4) || !rd(c->languages.data(), Tph * 4) ||
        !rd(c->durations.data(), Tph * 4)) return false;
    auto rdv = [&](std::vector<float>* v) {
        v->resize(T);
        return rd(v->data(), (size_t)T * 4);
    };
    if (!rdv(&c->f0) || !rdv(&c->br) || !rdv(&c->vc) || !rdv(&c->tn) ||
        !rdv(&c->gender) || !rdv(&c->velocity)) return false;
    c->spk.resize((size_t)T * 384);
    return rd(c->spk.data(), c->spk.size() * 4);
}

void usage() {
    std::printf(
        "diffsinger-cli (M1)\n"
        "  inspect --model <dir> [--threads N]\n"
        "  duration --model <dir> --input <case.bin> --out <out.bin> [--backend cpu|vulkan] [--threads N] [--verbose]\n"
        "  pitch    --model <dir> --input <pitch_case.bin> --out <pred.bin> [--backend cpu|vulkan] [--seed S] [--iters N]\n"
        "  variance --model <dir> --input <variance_case.bin> --out <values.bin> [--backend cpu|vulkan] [--seed S] [--iters N]\n"
        "  bench    --model <dir> --input <case.bin> [--backend cpu|vulkan] [--iters N]\n");
}

int cmd_inspect(const std::string& model_dir) {
    std::ifstream f(model_dir + "/model_config.json");
    if (!f) { std::printf("missing model_config.json in %s\n", model_dir.c_str()); return 1; }
    auto j = nlohmann::json::parse(f);
    std::printf("model: %s\n", model_dir.c_str());
    std::printf("config: %s\n", j.dump(2).c_str());
    for (const char* name : {"linguistic.dur.gguf", "dur.gguf"}) {
        std::ifstream mf(model_dir + "/" + name, std::ios::binary | std::ios::ate);
        if (!mf) { std::printf("  %-24s MISSING\n", name); continue; }
        std::printf("  %-24s %.2f MB\n", name, (double)mf.tellg() / 1e6);
    }
    return 0;
}

int cmd_duration(const std::string& model_dir, const std::string& in_path, const std::string& out_path,
                 ds_backend backend, int threads, bool verbose) {
    Case c;
    if (!read_case(in_path, &c)) { std::printf("failed to read case: %s\n", in_path.c_str()); return 1; }

    ds_options opts = {};
    opts.backend = backend;
    opts.n_threads = threads;
    opts.verbose = verbose ? 1 : 0;
    ds_engine* eng = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    if (ds_engine_create(model_dir.c_str(), &opts, &eng) != 0) {
        std::printf("engine init failed: %s\n", ds_last_error());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();

    ds_duration_request req = {};
    req.tokens = c.tokens.data();
    req.n_tokens = c.n_tokens;
    req.languages = c.languages.data();
    req.word_div = c.word_div.data();
    req.n_words = c.n_words;
    req.word_dur = c.word_dur.data();
    req.ph_midi = c.ph_midi.data();
    req.spk_embed = c.spk.data();

    ds_duration_result res = {};
    if (ds_run_duration(eng, &req, &res) != 0) {
        std::printf("duration failed: %s\n", ds_last_error());
        ds_engine_destroy(eng);
        return 1;
    }
    auto t2 = std::chrono::steady_clock::now();

    if (!out_path.empty()) {
        std::ofstream of(out_path, std::ios::binary);
        if (!of) { std::printf("cannot write %s\n", out_path.c_str()); return 1; }
        of.write((const char*)res.ph_dur, res.n_tokens * 4);
        of.write((const char*)res.ph_dur_frames, res.n_tokens * 4);
    }
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double run_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("init %.1f ms, duration %.1f ms, tokens=%d words=%d\n", init_ms, run_ms,
                res.n_tokens, c.n_words);
    if (verbose) {
        for (int i = 0; i < res.n_tokens && i < 24; i++) {
            std::printf("  ph[%d] dur=%.3f frames=%d\n", i, res.ph_dur[i], res.ph_dur_frames[i]);
        }
    }
    ds_duration_result_free(&res);
    ds_engine_destroy(eng);
    return 0;
}


struct PitchCase {
    int32_t n_tokens = 0, n_frames = 0, n_notes = 0;
    std::vector<int32_t> tokens, languages, ph_dur, note_rest, note_dur, retake;
    std::vector<float> note_midi, pitch, expr, spk, noise;
};

bool read_pitch_case(const std::string& path, PitchCase* c) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    auto rd = [&](void* p, size_t n) { return (bool)f.read((char*)p, (std::streamsize)n); };
    if (!rd(&c->n_tokens, 4) || !rd(&c->n_frames, 4) || !rd(&c->n_notes, 4)) return false;
    const int Tph = c->n_tokens, T = c->n_frames, N = c->n_notes;
    c->tokens.resize(Tph); c->languages.resize(Tph); c->ph_dur.resize(Tph);
    if (!rd(c->tokens.data(), Tph * 4) || !rd(c->languages.data(), Tph * 4) ||
        !rd(c->ph_dur.data(), Tph * 4)) return false;
    c->note_midi.resize(N); c->note_rest.resize(N); c->note_dur.resize(N);
    if (!rd(c->note_midi.data(), (size_t)N * 4) ||
        !rd(c->note_rest.data(), (size_t)N * 4) ||
        !rd(c->note_dur.data(), (size_t)N * 4)) return false;
    c->pitch.resize(T); c->expr.resize(T); c->retake.resize(T);
    if (!rd(c->pitch.data(), (size_t)T * 4) || !rd(c->expr.data(), (size_t)T * 4) ||
        !rd(c->retake.data(), (size_t)T * 4)) return false;
    c->spk.resize((size_t)T * 384);
    if (!rd(c->spk.data(), c->spk.size() * 4)) return false;
    c->noise.resize((size_t)T * 64);
    return rd(c->noise.data(), c->noise.size() * 4);
}

struct VarianceCase {
    int32_t n_tokens = 0, n_frames = 0, n_features = 3;
    std::vector<int32_t> tokens, languages, ph_dur, retake;
    std::vector<float> pitch, values, spk, noise;
};

bool read_variance_case(const std::string& path, VarianceCase* c) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    auto rd = [&](void* p, size_t n) { return (bool)f.read((char*)p, (std::streamsize)n); };
    if (!rd(&c->n_tokens, 4) || !rd(&c->n_frames, 4)) return false;
    const int Tph = c->n_tokens, T = c->n_frames, F = c->n_features, R = 24;
    c->tokens.resize(Tph); c->languages.resize(Tph); c->ph_dur.resize(Tph);
    if (!rd(c->tokens.data(), Tph * 4) || !rd(c->languages.data(), Tph * 4) ||
        !rd(c->ph_dur.data(), Tph * 4)) return false;
    c->pitch.resize(T);
    if (!rd(c->pitch.data(), (size_t)T * 4)) return false;
    c->values.resize((size_t)F * T); c->retake.resize((size_t)F * T);
    if (!rd(c->values.data(), c->values.size() * 4)) return false;
    if (!rd(c->retake.data(), c->retake.size() * 4)) return false;
    c->spk.resize((size_t)T * 384);
    if (!rd(c->spk.data(), c->spk.size() * 4)) return false;
    c->noise.resize((size_t)F * R * T);
    return rd(c->noise.data(), c->noise.size() * 4);
}


struct RenderCase {
    int32_t n_tokens = 0, n_frames = 0, n_words = 0;
    std::vector<int32_t> tokens, languages, word_div, word_dur, ph_midi;
    std::vector<float> f0, gender, velocity, spk;  // spk [384]
};

bool read_render_case(const std::string& path, RenderCase* c) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    auto rd = [&](void* p, size_t n) { return (bool)f.read((char*)p, (std::streamsize)n); };
    if (!rd(&c->n_tokens, 4) || !rd(&c->n_frames, 4) || !rd(&c->n_words, 4)) return false;
    const int Tph = c->n_tokens, T = c->n_frames, W = c->n_words;
    c->tokens.resize(Tph); c->languages.resize(Tph); c->ph_midi.resize(Tph);
    if (!rd(c->tokens.data(), Tph * 4) || !rd(c->languages.data(), Tph * 4) ||
        !rd(c->ph_midi.data(), Tph * 4)) return false;
    c->word_div.resize(W); c->word_dur.resize(W);
    if (!rd(c->word_div.data(), W * 4) || !rd(c->word_dur.data(), W * 4)) return false;
    auto rdv = [&](std::vector<float>* v) { v->resize(T); return rd(v->data(), (size_t)T * 4); };
    if (!rdv(&c->f0) || !rdv(&c->gender) || !rdv(&c->velocity)) return false;
    c->spk.resize(384);
    return rd(c->spk.data(), 384 * 4);
}


int cmd_vocoder(const std::string& model_dir, const std::string& mel_path, const std::string& f0_path,
                const std::string& out_path, ds_backend backend, int threads, int iters) {
    std::ifstream mf(mel_path, std::ios::binary | std::ios::ate);
    if (!mf) { std::printf("cannot read mel: %s\n", mel_path.c_str()); return 1; }
    const size_t mel_bytes = (size_t)mf.tellg();
    mf.seekg(0);
    std::vector<float> mel(mel_bytes / 4);
    if (!mf.read((char*)mel.data(), (std::streamsize)mel_bytes)) { std::printf("mel read failed\n"); return 1; }
    const int n_frames = (int)(mel.size() / 128);
    std::ifstream ff(f0_path, std::ios::binary);
    std::vector<float> f0((size_t)n_frames);
    if (!ff || !ff.read((char*)f0.data(), (std::streamsize)n_frames * 4)) {
        std::printf("cannot read f0: %s\n", f0_path.c_str());
        return 1;
    }
    ds_options opts = {};
    opts.backend = backend; opts.n_threads = threads;
    ds_engine* eng = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    if (ds_engine_create(model_dir.c_str(), &opts, &eng) != 0) {
        std::printf("engine init failed: %s\n", ds_last_error());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    ds_vocoder_request req = {};
    req.mel = mel.data(); req.f0 = f0.data(); req.n_frames = n_frames; req.n_mel_bins = 128;
    ds_vocoder_result res = {};
    double best = 1e30, total = 0;
    for (int i = 0; i < iters; i++) {
        ds_vocoder_result_free(&res);
        auto r0 = std::chrono::steady_clock::now();
        if (ds_run_vocoder(eng, &req, &res) != 0) {
            std::printf("vocoder failed: %s\n", ds_last_error());
            ds_engine_destroy(eng);
            return 1;
        }
        auto r1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(r1 - r0).count();
        total += ms; best = ms < best ? ms : best;
    }
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("init %.1f ms, vocoder %.1f ms (avg %.1f, best %.1f over %d), samples=%d (%.3fs @44.1k)\n",
                init_ms, total / iters, total / iters, best, iters, res.n_samples,
                res.n_samples / 44100.0);
    if (!out_path.empty() && res.wav) {
        std::ofstream of(out_path, std::ios::binary);
        if (!of) { std::printf("cannot write %s\n", out_path.c_str()); return 1; }
        of.write((const char*)res.wav, (std::streamsize)res.n_samples * 4);
    }
    ds_vocoder_result_free(&res);
    ds_engine_destroy(eng);
    return 0;
}

int cmd_render(const std::string& model_dir, const std::string& in_path, const std::string& out_path,
               ds_backend backend, int threads, float depth, int steps, int cache_dit_fn, uint32_t seed,
               int iters) {
    RenderCase c;
    if (!read_render_case(in_path, &c)) { std::printf("failed to read render case: %s\n", in_path.c_str()); return 1; }
    ds_options opts = {};
    opts.backend = backend; opts.n_threads = threads;
    ds_engine* eng = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    if (ds_engine_create(model_dir.c_str(), &opts, &eng) != 0) {
        std::printf("engine init failed: %s\n", ds_last_error());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    ds_render_request req = {};
    req.tokens = c.tokens.data(); req.n_tokens = c.n_tokens;
    req.languages = c.languages.data();
    req.word_div = c.word_div.data(); req.n_words = c.n_words; req.word_dur = c.word_dur.data();
    req.ph_midi = c.ph_midi.data();
    req.f0 = c.f0.data(); req.n_frames = c.n_frames;
    req.gender = c.gender.data(); req.velocity = c.velocity.data();
    req.spk = c.spk.data();
    req.depth = depth; req.steps = steps; req.cache_dit_fn = cache_dit_fn; req.seed = seed;
    ds_render_result res = {};
    double best = 1e30, total = 0;
    for (int i = 0; i < iters; i++) {
        ds_render_result_free(&res);
        auto r0 = std::chrono::steady_clock::now();
        if (ds_run_render(eng, &req, &res) != 0) {
            std::printf("render failed: %s\n", ds_last_error());
            ds_engine_destroy(eng);
            return 1;
        }
        auto r1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(r1 - r0).count();
        total += ms; best = ms < best ? ms : best;
    }
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("init %.1f ms, render %.1f ms (avg %.1f, best %.1f over %d), frames=%d bins=%d\n",
                init_ms, total / iters, total / iters, best, iters, res.n_frames, res.n_mel_bins);
    if (!out_path.empty() && res.mel) {
        std::ofstream of(out_path, std::ios::binary);
        if (!of) { std::printf("cannot write %s\n", out_path.c_str()); return 1; }
        of.write((const char*)res.mel, (std::streamsize)res.n_frames * res.n_mel_bins * 4);
    }
    ds_render_result_free(&res);
    ds_engine_destroy(eng);
    return 0;
}

int cmd_pitch(const std::string& model_dir, const std::string& in_path, const std::string& out_path,
              ds_backend backend, int threads, uint32_t seed, int iters) {
    PitchCase c;
    if (!read_pitch_case(in_path, &c)) { std::printf("failed to read pitch case: %s\n", in_path.c_str()); return 1; }
    ds_options opts = {};
    opts.backend = backend; opts.n_threads = threads;
    ds_engine* eng = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    if (ds_engine_create(model_dir.c_str(), &opts, &eng) != 0) {
        std::printf("engine init failed: %s\n", ds_last_error());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    ds_pitch_request req = {};
    req.tokens = c.tokens.data(); req.n_tokens = c.n_tokens;
    req.languages = c.languages.data(); req.ph_dur = c.ph_dur.data();
    req.note_midi = c.note_midi.data(); req.n_notes = c.n_notes;
    req.note_rest = c.note_rest.data(); req.note_dur = c.note_dur.data();
    req.pitch = c.pitch.data(); req.expr = c.expr.data();
    req.retake = c.retake.data();
    req.spk = nullptr;
    req.n_frames = c.n_frames;
    req.noise = c.noise.empty() ? nullptr : c.noise.data();
    req.seed = seed;
    ds_pitch_result res = {};
    double best = 1e30, total = 0;
    for (int i = 0; i < iters; i++) {
        ds_pitch_result_free(&res);
        auto r0 = std::chrono::steady_clock::now();
        if (ds_run_pitch(eng, &req, &res) != 0) {
            std::printf("pitch failed: %s\n", ds_last_error());
            ds_engine_destroy(eng);
            return 1;
        }
        auto r1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(r1 - r0).count();
        total += ms; best = ms < best ? ms : best;
    }
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("init %.1f ms, pitch %.1f ms (avg %.1f, best %.1f over %d), frames=%d\n",
                init_ms, total / iters, total / iters, best, iters, res.n_frames);
    if (!out_path.empty() && res.pitch_pred) {
        std::ofstream of(out_path, std::ios::binary);
        if (!of) { std::printf("cannot write %s\n", out_path.c_str()); return 1; }
        of.write((const char*)res.pitch_pred, (std::streamsize)res.n_frames * 4);
    }
    ds_pitch_result_free(&res);
    ds_engine_destroy(eng);
    return 0;
}

int cmd_variance(const std::string& model_dir, const std::string& in_path, const std::string& out_path,
                 ds_backend backend, int threads, uint32_t seed, int iters) {
    VarianceCase c;
    if (!read_variance_case(in_path, &c)) { std::printf("failed to read variance case: %s\n", in_path.c_str()); return 1; }
    ds_options opts = {};
    opts.backend = backend; opts.n_threads = threads;
    ds_engine* eng = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    if (ds_engine_create(model_dir.c_str(), &opts, &eng) != 0) {
        std::printf("engine init failed: %s\n", ds_last_error());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    ds_variance_request req = {};
    req.tokens = c.tokens.data(); req.n_tokens = c.n_tokens;
    req.languages = c.languages.data(); req.ph_dur = c.ph_dur.data();
    req.pitch = c.pitch.data();
    req.values = c.values.data(); req.retake = c.retake.data();
    req.n_features = c.n_features;
    req.n_frames = c.n_frames;
    req.noise = c.noise.empty() ? nullptr : c.noise.data();
    req.seed = seed;
    ds_variance_result res = {};
    double best = 1e30, total = 0;
    for (int i = 0; i < iters; i++) {
        ds_variance_result_free(&res);
        auto r0 = std::chrono::steady_clock::now();
        if (ds_run_variance(eng, &req, &res) != 0) {
            std::printf("variance failed: %s\n", ds_last_error());
            ds_engine_destroy(eng);
            return 1;
        }
        auto r1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(r1 - r0).count();
        total += ms; best = ms < best ? ms : best;
    }
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("init %.1f ms, variance %.1f ms (avg %.1f, best %.1f over %d), frames=%d features=%d\n",
                init_ms, total / iters, total / iters, best, iters, res.n_frames, res.n_features);
    if (!out_path.empty() && res.values) {
        std::ofstream of(out_path, std::ios::binary);
        if (!of) { std::printf("cannot write %s\n", out_path.c_str()); return 1; }
        of.write((const char*)res.values, (std::streamsize)res.n_features * res.n_frames * 4);
    }
    ds_variance_result_free(&res);
    ds_engine_destroy(eng);
    return 0;
}

int cmd_acoustic(const std::string& model_dir, const std::string& in_path, const std::string& out_path,
                 const std::string& noise_path, ds_backend backend, int threads, float depth, int steps,
                 uint32_t seed, int iters) {
    AcousticCase c;
    if (!read_acoustic_case(in_path, &c)) { std::printf("failed to read case: %s\n", in_path.c_str()); return 1; }
    std::vector<float> noise;
    if (!noise_path.empty()) {
        std::ifstream nf(noise_path, std::ios::binary | std::ios::ate);
        if (!nf) { std::printf("cannot read noise: %s\n", noise_path.c_str()); return 1; }
        const size_t n = (size_t)nf.tellg() / 4;
        noise.resize(n);
        nf.seekg(0);
        nf.read((char*)noise.data(), (std::streamsize)(n * 4));
        if ((int)noise.size() != c.n_frames * 128) { std::printf("noise size mismatch\n"); return 1; }
    }
    ds_options opts = {};
    opts.backend = backend;
    opts.n_threads = threads;
    ds_engine* eng = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    if (ds_engine_create(model_dir.c_str(), &opts, &eng) != 0) {
        std::printf("engine init failed: %s\n", ds_last_error());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    ds_acoustic_request req = {};
    req.tokens = c.tokens.data(); req.n_tokens = c.n_tokens;
    req.languages = c.languages.data();
    req.durations = c.durations.data();
    req.f0 = c.f0.data(); req.breathiness = c.br.data(); req.voicing = c.vc.data();
    req.tension = c.tn.data(); req.gender = c.gender.data(); req.velocity = c.velocity.data();
    req.spk_embed = c.spk.data();
    req.n_frames = c.n_frames;
    req.depth = depth; req.steps = steps; req.seed = seed;
    req.noise = noise.empty() ? nullptr : noise.data();
    double total = 0, best = 1e30;
    ds_acoustic_result res = {};
    for (int i = 0; i < iters; i++) {
        ds_acoustic_result_free(&res);
        auto r0 = std::chrono::steady_clock::now();
        if (ds_run_acoustic(eng, &req, &res) != 0) {
            std::printf("acoustic failed: %s\n", ds_last_error());
            ds_engine_destroy(eng);
            return 1;
        }
        auto r1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(r1 - r0).count();
        total += ms; best = ms < best ? ms : best;
    }
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("init %.1f ms, acoustic %.1f ms (avg %.1f, best %.1f over %d), frames=%d\n",
                init_ms, total / iters, total / iters, best, iters, res.n_frames);
    if (!out_path.empty() && res.mel) {
        std::ofstream of(out_path, std::ios::binary);
        if (!of) { std::printf("cannot write %s\n", out_path.c_str()); return 1; }
        of.write((const char*)res.mel, (std::streamsize)res.n_frames * res.n_mel_bins * 4);
    }
    ds_acoustic_result_free(&res);
    ds_engine_destroy(eng);
    return 0;
}
int cmd_bench(const std::string& model_dir, const std::string& in_path, ds_backend backend, int iters) {
    Case c;
    if (!read_case(in_path, &c)) { std::printf("failed to read case: %s\n", in_path.c_str()); return 1; }
    ds_options opts = {};
    opts.backend = backend;
    opts.n_threads = 0;
    ds_engine* eng = nullptr;
    if (ds_engine_create(model_dir.c_str(), &opts, &eng) != 0) {
        std::printf("engine init failed: %s\n", ds_last_error());
        return 1;
    }
    ds_duration_request req = {};
    req.tokens = c.tokens.data(); req.n_tokens = c.n_tokens;
    req.languages = c.languages.data();
    req.word_div = c.word_div.data(); req.n_words = c.n_words; req.word_dur = c.word_dur.data();
    req.ph_midi = c.ph_midi.data(); req.spk_embed = c.spk.data();
    std::vector<double> times;
    for (int i = 0; i < iters; i++) {
        ds_duration_result res = {};
        auto t0 = std::chrono::steady_clock::now();
        if (ds_run_duration(eng, &req, &res) != 0) {
            std::printf("run failed: %s\n", ds_last_error());
            ds_engine_destroy(eng);
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        ds_duration_result_free(&res);
    }
    double best = times[0], sum = 0;
    for (double t : times) { best = t < best ? t : best; sum += t; }
    std::printf("duration bench: n=%d avg=%.2f ms best=%.2f ms\n", iters, sum / times.size(), best);
    ds_engine_destroy(eng);
    return 0;
}

ds_backend parse_backend(const std::string& s) {
    if (s == "cpu") return DS_BACKEND_CPU;
    if (s == "vulkan" || s == "gpu") return DS_BACKEND_VULKAN;
    return DS_BACKEND_AUTO;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    const std::string cmd = argv[1];
    std::string model_dir, input, out, noise_path;
    ds_backend backend = DS_BACKEND_AUTO;
    int threads = 0;
    int iters = 1;
    int steps = 0;
    float depth = 0.0f;
    uint32_t seed = 0;
    int cache_dit_fn = 0;
    std::string f0_path;
    bool verbose = false;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--model") model_dir = next();
        else if (a == "--input") input = next();
        else if (a == "--out") out = next();
        else if (a == "--backend") backend = parse_backend(next());
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--iters") iters = std::atoi(next().c_str());
        else if (a == "--steps") steps = std::atoi(next().c_str());
        else if (a == "--depth") depth = (float)std::atof(next().c_str());
        else if (a == "--seed") seed = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--noise") noise_path = next();
        else if (a == "--cache-dit") cache_dit_fn = std::atoi(next().c_str());
        else if (a == "--f0") f0_path = next();
        else if (a == "--verbose") verbose = true;
        else { std::printf("unknown arg: %s\n", a.c_str()); usage(); return 1; }
    }
    if (model_dir.empty()) { usage(); return 1; }
    if (cmd == "inspect") return cmd_inspect(model_dir);
    if (cmd == "duration") return cmd_duration(model_dir, input, out, backend, threads, verbose);
    if (cmd == "acoustic") return cmd_acoustic(model_dir, input, out, noise_path, backend, threads, depth, steps, seed, iters);
    if (cmd == "pitch") return cmd_pitch(model_dir, input, out, backend, threads, seed, iters);
    if (cmd == "render") return cmd_render(model_dir, input, out, backend, threads, depth, steps,
                                           cache_dit_fn, seed, iters);
    if (cmd == "vocoder") return cmd_vocoder(model_dir, input, f0_path, out, backend, threads, iters);
    if (cmd == "variance") return cmd_variance(model_dir, input, out, backend, threads, seed, iters);
    if (cmd == "bench") return cmd_bench(model_dir, input, backend, iters);
    usage();
    return 1;
}



