// Vocoder parity: PC-NSF-HiFiGAN ggml port vs torch reference waveform.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "models/vocoder.h"

static bool read_file(const std::string& p, std::vector<char>* b) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    b->resize((size_t)n);
    const bool ok = std::fread(b->data(), 1, (size_t)n, f) == (size_t)n;
    std::fclose(f);
    return ok;
}

int main(int argc, char** argv) {
    std::string model_dir = "models/vocoder", case_dir = "testdata/vocoder0";
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--model") model_dir = next();
        else if (a == "--case") case_dir = next();
    }
    std::string err;
    auto backend = ds::Backend::create("cpu", 8, &err);
    if (!backend) { std::printf("backend: %s\n", err.c_str()); return 1; }
    ds::Config cfg;
    ds::VocoderStage voc;
    if (!voc.load(model_dir, backend.get(), cfg, &err)) { std::printf("load: %s\n", err.c_str()); return 1; }

    std::vector<char> raw;
    if (!read_file(case_dir + "/in.bin", &raw)) { std::printf("cannot read in.bin\n"); return 1; }
    int32_t T = 0;
    std::memcpy(&T, raw.data(), 4);
    ds::VocoderInputs in;
    in.n_frames = T;
    in.mel.resize((size_t)T * 128);
    std::memcpy(in.mel.data(), raw.data() + 4, in.mel.size() * 4);
    in.f0.resize((size_t)T);
    std::memcpy(in.f0.data(), raw.data() + 4 + in.mel.size() * 4, (size_t)T * 4);

    std::vector<float> wav;
    if (!voc.run(in, &wav, &err)) { std::printf("run: %s\n", err.c_str()); return 1; }
    std::vector<char> rb;
    if (!read_file(case_dir + "/ref_wav.bin", &rb)) { std::printf("cannot read ref_wav.bin\n"); return 1; }
    const float* ref = (const float*)rb.data();
    const size_t n = rb.size() / 4;
    if (wav.size() != n) { std::printf("length mismatch: got %d ref %d\n", (int)wav.size(), (int)n); return 1; }
    double mx = 0, sum = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = std::fabs((double)wav[i] - ref[i]);
        mx = std::max(mx, d); sum += d;
    }
    std::printf("vocoder wav: samples=%d max_abs=%.6e mean_abs=%.6e\n", (int)n, mx, sum / (double)n);
    const bool ok = mx < 5e-3;
    std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
