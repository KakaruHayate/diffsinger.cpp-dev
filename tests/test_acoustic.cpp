// Acoustic stage parity: fs2 condition + ConvNeXt aux decoder against ONNX references.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "models/acoustic.h"

static bool read_all(const std::string& p, std::vector<char>* buf) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    buf->resize((size_t)n);
    const bool ok = std::fread(buf->data(), 1, (size_t)n, f) == (size_t)n;
    std::fclose(f);
    return ok;
}

int main(int argc, char** argv) {
    std::string model_dir, case_dir;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--model") model_dir = next();
        else if (a == "--case") case_dir = next();
    }
    if (model_dir.empty() || case_dir.empty()) {
        std::printf("usage: test_acoustic --model <dir> --case <dir>\n");
        return 2;
    }
    std::string err;
    auto backend = ds::Backend::create("cpu", 8, &err);
    if (!backend) { std::printf("backend: %s\n", err.c_str()); return 1; }
    ds::Config cfg;
    if (!cfg.load(model_dir + "/model_config.json", &err)) {
        std::printf("config: %s\n", err.c_str()); return 1;
    }
    ds::AcousticStage stage;
    if (!stage.load(model_dir, backend.get(), cfg, &err)) {
        std::printf("load: %s\n", err.c_str()); return 1;
    }

    std::vector<char> raw;
    if (!read_all(case_dir + "/in.bin", &raw)) { std::printf("cannot read in.bin\n"); return 1; }
    size_t off = 0;
    auto rd_i32 = [&]() { int32_t v; std::memcpy(&v, raw.data() + off, 4); off += 4; return v; };
    auto rd_f32 = [&]() { float v; std::memcpy(&v, raw.data() + off, 4); off += 4; return v; };
    const int32_t Tph = rd_i32(), T = rd_i32();
    ds::AcousticInputs in;
    in.tokens.resize(Tph); in.languages.resize(Tph); in.durations.resize(Tph);
    for (int i = 0; i < Tph; i++) in.tokens[i] = rd_i32();
    for (int i = 0; i < Tph; i++) in.languages[i] = rd_i32();
    for (int i = 0; i < Tph; i++) in.durations[i] = rd_i32();
    in.f0.resize(T); in.breathiness.resize(T); in.voicing.resize(T); in.tension.resize(T);
    in.gender.resize(T); in.velocity.resize(T);
    for (int i = 0; i < T; i++) in.f0[i] = rd_f32();
    for (int i = 0; i < T; i++) in.breathiness[i] = rd_f32();
    for (int i = 0; i < T; i++) in.voicing[i] = rd_f32();
    for (int i = 0; i < T; i++) in.tension[i] = rd_f32();
    for (int i = 0; i < T; i++) in.gender[i] = rd_f32();
    for (int i = 0; i < T; i++) in.velocity[i] = rd_f32();
    std::vector<float> spk_tc((size_t)T * cfg.hidden_size);
    for (size_t i = 0; i < spk_tc.size(); i++) spk_tc[i] = rd_f32();
    in.spk_embed.assign((size_t)cfg.hidden_size * T, 0.0f);
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < cfg.hidden_size; c++) {
            in.spk_embed[(size_t)c * T + t] = spk_tc[(size_t)t * cfg.hidden_size + c];
        }
    }

    auto compare = [](const std::string& name, const std::string& ref_path,
                      const std::vector<float>& got) -> bool {
        std::vector<char> rb;
        if (!read_all(ref_path, &rb)) { std::printf("%s: cannot read ref\n", name.c_str()); return false; }
        if (rb.size() != got.size() * sizeof(float)) {
            std::printf("%s: size mismatch ref=%zu got=%zu\n", name.c_str(), rb.size() / 4, got.size());
            return false;
        }
        const float* ref = (const float*)rb.data();
        double mx = 0, sum = 0;
        for (size_t i = 0; i < got.size(); i++) {
            const double d = std::fabs((double)got[i] - ref[i]);
            mx = d > mx ? d : mx;
            sum += d;
        }
        std::printf("%-14s max_abs=%.6e mean_abs=%.6e\n", name.c_str(), mx, sum / got.size());
        return mx < 2e-4;
    };

    std::vector<float> condition;
    int n_frames = 0;
    if (!stage.run_condition(in, &condition, &n_frames, &err)) {
        std::printf("condition: %s\n", err.c_str()); return 1;
    }
    std::printf("condition shape: frames=%d channels=%d\n", n_frames, cfg.hidden_size);
    bool ok = compare("condition", case_dir + "/ref_condition.bin", condition);

    std::vector<float> mel;
    if (!stage.run_aux(condition, n_frames, &mel, &err)) {
        std::printf("aux: %s\n", err.c_str()); return 1;
    }
    std::printf("aux mel shape: frames=%d bins=%d\n", n_frames, cfg.mel_bins);
    ok = compare("aux_mel", case_dir + "/ref_aux.bin", mel) && ok;

    std::vector<char> nb;
    if (!read_all(case_dir + "/noise.bin", &nb)) { std::printf("cannot read noise.bin\n"); return 1; }
    std::vector<float> noise((size_t)cfg.mel_bins * n_frames);
    const float* nrow = (const float*)nb.data();
    // channel-major vector index is t*M + m; file rows are (T, M) -> identical flat order
    std::memcpy(noise.data(), nrow, noise.size() * sizeof(float));
    std::vector<float> mel_final;
    if (!stage.run_reflow(condition, mel, noise, 0.6f, 20, n_frames, &mel_final, &err)) {
        std::printf("reflow: %s\n", err.c_str()); return 1;
    }
    ok = compare("mel_final", case_dir + "/ref_mel.bin", mel_final) && ok;
    std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}


