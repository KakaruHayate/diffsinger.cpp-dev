// Variance stage parity: linguistic encoder + variance preprocessing + reflow + retake blend.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "models/variance.h"
#include "models/variance_ling.h"

static bool read_all(const std::string& p, std::vector<char>* buf) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    buf->resize((size_t)n);
    const bool ok = std::fread(buf->data(), 1, (size_t)n, f) == (size_t)n;
    std::fclose(f);
    return ok;
}
struct Reader {
    const std::vector<char>& raw; size_t off = 0;
    int32_t i32() { int32_t v; std::memcpy(&v, raw.data() + off, 4); off += 4; return v; }
    float f32() { float v; std::memcpy(&v, raw.data() + off, 4); off += 4; return v; }
};

int main(int argc, char** argv) {
    std::string model_dir, case_dir;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--model") model_dir = next();
        else if (a == "--case") case_dir = next();
    }
    if (model_dir.empty() || case_dir.empty()) {
        std::printf("usage: test_variance --model <dir> --case <dir>\n");
        return 2;
    }
    std::string err;
    auto backend = ds::Backend::create("cpu", 8, &err);
    if (!backend) { std::printf("backend: %s\n", err.c_str()); return 1; }
    ds::Config cfg;
    if (!cfg.load(model_dir + "/model_config.json", &err)) { std::printf("config: %s\n", err.c_str()); return 1; }
    ds::VarianceLinguisticStage ling;
    if (!ling.load(model_dir, backend.get(), cfg, &err)) { std::printf("ling: %s\n", err.c_str()); return 1; }
    ds::VarianceStage var;
    if (!var.load(model_dir, backend.get(), cfg, &err)) { std::printf("var: %s\n", err.c_str()); return 1; }
    const int F = (int)cfg.variance_prediction_list.size();

    std::vector<char> raw;
    if (!read_all(case_dir + "/in.bin", &raw)) { std::printf("cannot read in.bin\n"); return 1; }
    Reader r{raw};
    const int Tph = r.i32(), T = r.i32();
    ds::VarianceInputs in;
    in.tokens.resize(Tph); in.ph_dur.resize(Tph);
    for (int i = 0; i < Tph; i++) in.tokens[i] = r.i32();
    for (int i = 0; i < Tph; i++) r.i32();  // languages (unused by ling run here)
    for (int i = 0; i < Tph; i++) in.ph_dur[i] = r.i32();
    in.pitch.resize(T);
    for (int i = 0; i < T; i++) in.pitch[i] = r.f32();
    in.values.assign((size_t)F * T, 0.0f);
    for (int f = 0; f < F; f++)
        for (int t = 0; t < T; t++) in.values[(size_t)f * T + t] = r.f32();
    in.retake.assign((size_t)F * T, 0);
    for (int f = 0; f < F; f++)
        for (int t = 0; t < T; t++) in.retake[(size_t)f * T + t] = r.i32();
    std::vector<float> spk_tc((size_t)T * 384);
    for (size_t i = 0; i < spk_tc.size(); i++) spk_tc[i] = r.f32();
    in.spk.assign((size_t)cfg.hidden_size, 0.0f);
    const int R = cfg.variance_repeat_bins;
    in.noise.resize((size_t)F * R * T);
    for (size_t i = 0; i < in.noise.size(); i++) in.noise[i] = r.f32();

    std::vector<float> enc;
    int n_enc = 0;
    std::vector<int32_t> langs(Tph, 0);
    if (!ling.run(in.tokens, langs, in.ph_dur, &enc, &n_enc, &err)) { std::printf("ling: %s\n", err.c_str()); return 1; }
    in.enc_out = enc;

    ds::VarianceOutputs out;
    if (!var.run(in, &out, &err)) { std::printf("variance: %s\n", err.c_str()); return 1; }
    std::printf("variance: frames=%d features=%d\n", out.n_frames, F);

    auto cmp_vec = [&](const std::string& name, const std::string& ref_path, const std::vector<float>& got,
                       size_t n, double tol) {
        std::vector<char> rb;
        if (!read_all(ref_path, &rb)) { std::printf("%s: cannot read ref\n", name.c_str()); return false; }
        const float* ref = (const float*)rb.data();
        double mx = 0, sum = 0;
        for (size_t i = 0; i < n; i++) { double d = std::fabs((double)got[i] - ref[i]); mx = std::max(mx, d); sum += d; }
        std::printf("%-18s max_abs=%.6e mean_abs=%.6e\n", name.c_str(), mx, sum / (double)n);
        return mx < tol;
    };
    bool ok = cmp_vec("variance_cond", case_dir + "/ref_variance_cond.bin", out.var_cond,
                      (size_t)cfg.hidden_size * T, 5e-4);
    int retake_total = 0;
    for (size_t i = 0; i < in.retake.size(); i++) retake_total += in.retake[i];
    std::printf("retake cells: %d / %d\n", retake_total, (int)in.retake.size());
    for (int f = 0; f < F; f++) {
        const std::string& name = cfg.variance_prediction_list[f];
        std::vector<float> mine(T);
        for (int t = 0; t < T; t++) mine[t] = out.pred[(size_t)f * T + t];
        std::vector<char> rb;
        if (!read_all(case_dir + "/ref_" + name + ".bin", &rb)) { std::printf("%s: no ref\n", name.c_str()); ok = false; continue; }
        const float* ref = (const float*)rb.data();
        double mx_rt = 0, mx_keep = 0;
        for (int t = 0; t < T; t++) {
            const double d = std::fabs((double)mine[t] - ref[t]);
            if (in.retake[(size_t)f * T + t]) mx_rt = std::max(mx_rt, d);
            else {
                mx_keep = std::max(mx_keep, std::fabs((double)mine[t] - in.values[(size_t)f * T + t]));
            }
        }
        std::printf("%-18s retake max=%.6e | keep==input max=%.6e\n", name.c_str(), mx_rt, mx_keep);
        // ONNX preds are only equal to ours where retake=1 (it has no output blending)
        ok = ok && (mx_rt < 5e-3) && (mx_keep < 1e-4);
    }
    std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
