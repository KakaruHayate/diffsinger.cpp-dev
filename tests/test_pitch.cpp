// Pitch stage parity: variance linguistic encoder + melody encoder + pitch reflow (with retake).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "models/pitch.h"
#include "models/variance_ling.h"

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

struct Reader {
    const std::vector<char>& raw;
    size_t off = 0;
    int32_t i32() { int32_t v; std::memcpy(&v, raw.data() + off, 4); off += 4; return v; }
    float f32() { float v; std::memcpy(&v, raw.data() + off, 4); off += 4; return v; }
};

template <typename Fn>
static bool compare(const std::string& name, const std::string& ref_path, size_t n, Fn get,
                    double tol) {
    std::vector<char> rb;
    if (!read_all(ref_path, &rb)) { std::printf("%s: cannot read ref\n", name.c_str()); return false; }
    if (rb.size() < n * sizeof(float)) { std::printf("%s: ref too small\n", name.c_str()); return false; }
    const float* ref = (const float*)rb.data();
    double mx = 0, sum = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = std::fabs((double)get(i) - ref[i]);
        mx = d > mx ? d : mx;
        sum += d;
    }
    std::printf("%-14s max_abs=%.6e mean_abs=%.6e\n", name.c_str(), mx, sum / (double)n);
    return mx < tol;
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
        std::printf("usage: test_pitch --model <dir> --case <dir>\n");
        return 2;
    }
    std::string err;
    auto backend = ds::Backend::create("cpu", 8, &err);
    if (!backend) { std::printf("backend: %s\n", err.c_str()); return 1; }
    ds::Config cfg;
    if (!cfg.load(model_dir + "/model_config.json", &err)) {
        std::printf("config: %s\n", err.c_str()); return 1;
    }
    ds::VarianceLinguisticStage ling;
    if (!ling.load(model_dir, backend.get(), cfg, &err)) {
        std::printf("ling load: %s\n", err.c_str()); return 1;
    }
    ds::PitchStage pitch;
    if (!pitch.load(model_dir, backend.get(), cfg, &err)) {
        std::printf("pitch load: %s\n", err.c_str()); return 1;
    }

    std::vector<char> raw;
    if (!read_all(case_dir + "/in.bin", &raw)) { std::printf("cannot read in.bin\n"); return 1; }
    Reader r{raw};
    const int Tph = r.i32(), T = r.i32(), N = r.i32();
    ds::PitchInputs in;
    in.tokens.resize(Tph); in.languages.resize(Tph); in.ph_dur.resize(Tph);
    for (int i = 0; i < Tph; i++) in.tokens[i] = r.i32();
    for (int i = 0; i < Tph; i++) in.languages[i] = r.i32();
    for (int i = 0; i < Tph; i++) in.ph_dur[i] = r.i32();
    in.note_midi.resize(N); in.note_rest.resize(N); in.note_dur.resize(N);
    for (int i = 0; i < N; i++) in.note_midi[i] = r.f32();
    for (int i = 0; i < N; i++) in.note_rest[i] = r.i32();
    for (int i = 0; i < N; i++) in.note_dur[i] = r.i32();
    in.pitch.resize(T); in.expr.resize(T); in.retake.resize(T);
    for (int i = 0; i < T; i++) in.pitch[i] = r.f32();
    for (int i = 0; i < T; i++) in.expr[i] = r.f32();
    for (int i = 0; i < T; i++) in.retake[i] = r.i32();
    in.spk.resize((size_t)T * 384);
    for (size_t i = 0; i < in.spk.size(); i++) in.spk[i] = r.f32();
    in.noise.resize((size_t)T * cfg.pitch_repeat_bins);
    for (size_t i = 0; i < in.noise.size(); i++) in.noise[i] = r.f32();

    std::vector<float> enc;
    int n_enc = 0;
    if (!ling.run(in.tokens, in.languages, in.ph_dur, &enc, &n_enc, &err)) {
        std::printf("ling: %s\n", err.c_str()); return 1;
    }
    std::printf("encoder_out: %d tokens, %d ch\n", n_enc, cfg.hidden_size);
    in.enc_out = enc;

    ds::PitchOutputs out;
    if (!pitch.run(in, &out, &err)) { std::printf("pitch: %s\n", err.c_str()); return 1; }
    std::printf("pitch: frames=%d cond=[%d x %d]\n", out.n_frames, cfg.hidden_size, out.n_frames);

    const int C = cfg.hidden_size;
    bool ok = compare("pitch_cond", case_dir + "/ref_pitch_cond.bin", (size_t)C * T,
                      [&](size_t i) { return out.pitch_cond[i]; }, 5e-4);
    ok = compare("base_pitch", case_dir + "/ref_base_pitch.bin", (size_t)T,
                 [&](size_t i) { return out.base_pitch[i]; }, 5e-4) && ok;
    {
        // ONNX pitch graphs do not contain the retake inpaint branch; when a torch inpaint
        // reference exists, always prefer it for pitch_pred.
        const std::string inpaint_ref = case_dir + "/ref_pitch_pred_inpaint.bin";
        std::vector<char> probe;
        const bool has_inpaint = read_all(inpaint_ref, &probe);
        const std::string ref_path = has_inpaint ? inpaint_ref : (case_dir + "/ref_pitch_pred.bin");
        ok = compare(has_inpaint ? "pitch_pred(inp)" : "pitch_pred", ref_path, (size_t)T,
                     [&](size_t i) { return out.pitch_pred[i]; }, 5e-3) && ok;
        if (has_inpaint) {
            // keep frames must reproduce the previous take exactly
            double mx = 0;
            for (int t = 0; t < T; t++) {
                if (out.retake_f[t]) continue;
                const double keep = out.base_pitch[t] + out.ref_delta[t];
                mx = std::max(mx, std::fabs((double)out.pitch_pred[t] - keep));
            }
            std::printf("%-14s max_abs=%.6e (keep frames == old take)\n", "retake_keep", mx);
            ok = mx < 1e-4 && ok;
        }
    }
    int retake_n = 0;
    for (int t = 0; t < T; t++) retake_n += out.retake_f[t];
    std::printf("retake frames: %d / %d\n", retake_n, T);
    std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

