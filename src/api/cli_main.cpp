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

void usage() {
    std::printf(
        "diffsinger-cli (M1)\n"
        "  inspect --model <dir> [--threads N]\n"
        "  duration --model <dir> --input <case.bin> --out <out.bin> [--backend cpu|vulkan] [--threads N] [--verbose]\n"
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
    std::string model_dir, input, out;
    ds_backend backend = DS_BACKEND_AUTO;
    int threads = 0;
    int iters = 5;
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
        else if (a == "--verbose") verbose = true;
        else { std::printf("unknown arg: %s\n", a.c_str()); usage(); return 1; }
    }
    if (model_dir.empty()) { usage(); return 1; }
    if (cmd == "inspect") return cmd_inspect(model_dir);
    if (cmd == "duration") return cmd_duration(model_dir, input, out, backend, threads, verbose);
    if (cmd == "bench") return cmd_bench(model_dir, input, backend, iters);
    usage();
    return 1;
}
