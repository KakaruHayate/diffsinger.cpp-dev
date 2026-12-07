// Engine-level ABI test: ds_run_pitch / ds_run_variance (external noise + seeded noise paths).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "diffsinger/diffsinger.h"

namespace {
struct Reader {
    std::vector<char> raw;
    size_t off = 0;
    bool open(const std::string& p) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const size_t n = (size_t)f.tellg();
        f.seekg(0);
        raw.resize(n);
        return (bool)f.read(raw.data(), (std::streamsize)n);
    }
    int32_t i32() { int32_t v; std::memcpy(&v, raw.data() + off, 4); off += 4; return v; }
    float f32() { float v; std::memcpy(&v, raw.data() + off, 4); off += 4; return v; }
};

std::vector<float> read_f32(const std::string& path) {
    Reader r;
    std::vector<float> v;
    if (!r.open(path)) return v;
    v.resize(r.raw.size() / 4);
    std::memcpy(v.data(), r.raw.data(), r.raw.size());
    return v;
}

double max_diff(const std::vector<float>& a, const float* b, size_t n) {
    double mx = 0;
    for (size_t i = 0; i < n; i++) mx = std::max(mx, std::fabs((double)a[i] - b[i]));
    return mx;
}
} // namespace

int main(int argc, char** argv) {
    std::string model_dir = "models/variance_ref";
    std::string data_dir = "testdata";
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--model") model_dir = next();
        else if (a == "--data") data_dir = next();
    }
    ds_options opts = {};
    opts.backend = DS_BACKEND_CPU;
    opts.n_threads = 8;
    ds_engine* eng = nullptr;
    if (ds_engine_create(model_dir.c_str(), &opts, &eng) != 0) {
        std::printf("engine create failed: %s\n", ds_last_error());
        return 1;
    }
    bool ok = true;

    // ---------- pitch: external noise vs inpaint reference ----------
    {
        Reader r;
        if (!r.open(data_dir + "/pitch0/in.bin")) { std::printf("cannot read pitch0\n"); return 1; }
        const int Tph = r.i32(), T = r.i32(), N = r.i32();
        ds_pitch_request req = {};
        std::vector<int32_t> tokens(Tph), langs(Tph), phdur(Tph), nrest(N), ndur(N), retake(T);
        std::vector<float> nmidi(N), pitch(T), expr(T), spk((size_t)T * 384), noise((size_t)T * 64);
        for (int i = 0; i < Tph; i++) tokens[i] = r.i32();
        for (int i = 0; i < Tph; i++) langs[i] = r.i32();
        for (int i = 0; i < Tph; i++) phdur[i] = r.i32();
        for (int i = 0; i < N; i++) nmidi[i] = r.f32();
        for (int i = 0; i < N; i++) nrest[i] = r.i32();
        for (int i = 0; i < N; i++) ndur[i] = r.i32();
        for (int i = 0; i < T; i++) pitch[i] = r.f32();
        for (int i = 0; i < T; i++) expr[i] = r.f32();
        for (int i = 0; i < T; i++) retake[i] = r.i32();
        for (size_t i = 0; i < spk.size(); i++) spk[i] = r.f32();
        for (size_t i = 0; i < noise.size(); i++) noise[i] = r.f32();
        req.tokens = tokens.data(); req.n_tokens = Tph;
        req.languages = langs.data(); req.ph_dur = phdur.data();
        req.note_midi = nmidi.data(); req.n_notes = N;
        req.note_rest = nrest.data(); req.note_dur = ndur.data();
        req.pitch = pitch.data(); req.expr = expr.data(); req.retake = retake.data();
        req.spk = spk.data(); req.n_frames = T;
        req.noise = noise.data(); req.seed = 0;

        ds_pitch_result a = {}, b = {};
        if (ds_run_pitch(eng, &req, &a) != 0) { std::printf("pitch ext failed: %s\n", ds_last_error()); ok = false; }
        else {
            const auto ref = read_f32(data_dir + "/pitch0/ref_pitch_pred_inpaint.bin");
            const double mx = max_diff(std::vector<float>(a.pitch_pred, a.pitch_pred + a.n_frames),
                                       ref.data(), ref.size());
            std::printf("abi pitch (external noise) vs inpaint ref: max=%.3e\n", mx);
            ok = ok && mx < 5e-3;
        }
        req.noise = nullptr;
        req.seed = 12345;
        ds_pitch_result c1 = {}, c2 = {};
        if (ds_run_pitch(eng, &req, &c1) != 0 || ds_run_pitch(eng, &req, &c2) != 0) {
            std::printf("pitch seeded failed: %s\n", ds_last_error());
            ok = false;
        } else {
            const bool same = std::memcmp(c1.pitch_pred, c2.pitch_pred, (size_t)c1.n_frames * 4) == 0;
            std::printf("abi pitch (seeded noise) deterministic: %s\n", same ? "yes" : "NO");
            ok = ok && same;
        }
        ds_pitch_result_free(&a);
        ds_pitch_result_free(&b);
        ds_pitch_result_free(&c1);
        ds_pitch_result_free(&c2);
    }

    // ---------- variance: retake blend property ----------
    {
        Reader r;
        if (!r.open(data_dir + "/var_mixed/in.bin")) { std::printf("cannot read var_mixed\n"); return 1; }
        const int Tph = r.i32(), T = r.i32();
        std::vector<int32_t> tokens(Tph), langs(Tph), phdur(Tph), retake((size_t)3 * T);
        std::vector<float> pitch(T), values((size_t)3 * T), spk((size_t)T * 384), noise((size_t)3 * 24 * T);
        for (int i = 0; i < Tph; i++) tokens[i] = r.i32();
        for (int i = 0; i < Tph; i++) langs[i] = r.i32();
        for (int i = 0; i < Tph; i++) phdur[i] = r.i32();
        for (int i = 0; i < T; i++) pitch[i] = r.f32();
        for (size_t i = 0; i < values.size(); i++) values[i] = r.f32();
        for (size_t i = 0; i < retake.size(); i++) retake[i] = r.i32();
        for (size_t i = 0; i < spk.size(); i++) spk[i] = r.f32();
        for (size_t i = 0; i < noise.size(); i++) noise[i] = r.f32();
        ds_variance_request req = {};
        req.tokens = tokens.data(); req.n_tokens = Tph;
        req.languages = langs.data(); req.ph_dur = phdur.data();
        req.pitch = pitch.data(); req.values = values.data(); req.retake = retake.data();
        req.n_features = 3; req.spk = spk.data(); req.n_frames = T;
        req.noise = noise.data(); req.seed = 0;
        ds_variance_result res = {};
        if (ds_run_variance(eng, &req, &res) != 0) {
            std::printf("variance failed: %s\n", ds_last_error());
            ok = false;
        } else {
            double keep_mx = 0, rt_mx = 0;
            const char* feats[3] = {"breathiness", "voicing", "tension"};
            for (int f = 0; f < 3; f++) {
                const auto ref = read_f32(data_dir + "/var_mixed/ref_" + feats[f] + ".bin");
                for (int t = 0; t < T; t++) {
                    const size_t i = (size_t)f * T + t;
                    if (retake[i]) rt_mx = std::max(rt_mx, std::fabs((double)res.values[i] - ref[t]));
                    else keep_mx = std::max(keep_mx, std::fabs((double)res.values[i] - values[i]));
                }
            }
            std::printf("abi variance: retake max=%.3e, keep==input max=%.3e\n", rt_mx, keep_mx);
            ok = ok && rt_mx < 5e-3 && keep_mx < 1e-4;
        }
        ds_variance_result_free(&res);
        req.noise = nullptr;
        req.seed = 777;
        ds_variance_result s1 = {}, s2 = {};
        if (ds_run_variance(eng, &req, &s1) != 0 || ds_run_variance(eng, &req, &s2) != 0) {
            std::printf("variance seeded failed: %s\n", ds_last_error());
            ok = false;
        } else {
            const bool same = std::memcmp(s1.values, s2.values,
                                          (size_t)s1.n_features * s1.n_frames * 4) == 0;
            std::printf("abi variance (seeded noise) deterministic: %s\n", same ? "yes" : "NO");
            ok = ok && same;
        }
        ds_variance_result_free(&s1);
        ds_variance_result_free(&s2);
    }

    ds_engine_destroy(eng);
    std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
