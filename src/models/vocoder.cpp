#include "models/vocoder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

#include "models/graph_common.h"

namespace ds {
namespace {

constexpr float LRELU_SLOPE = 0.1f;
bool g_fast_conv = false;   // set per run(): Vulkan defaults to the fast F16 im2col path

// ggml convolution data convention for this stage: x is [T, C] (ne0 = time).
ggml_tensor* conv1d(GraphCtx& c, const std::string& name, ggml_tensor* x, int pad,
                    std::string* err, int dil = 1) {
    ggml_tensor* W = g_req(c, name + ".weight", err);
    ggml_tensor* B = g_req(c, name + ".bias", err);
    if (!W || !B) return nullptr;
    if (getenv("DS_VOCODER_DEBUG")) {
        std::printf("[voc] conv %-22s x=[%ld,%ld] w=[%ld,%ld,%ld] pad=%d dil=%d\n", name.c_str(),
                    (long)x->ne[0], (long)x->ne[1], (long)W->ne[0], (long)W->ne[1], (long)W->ne[2],
                    pad, dil);
        std::fflush(stdout);
    }
    // F32 im2col keeps the vocoder on the f32 red line (ggml_conv_1d would use an F16
    // im2col buffer even for F32 kernels). DS_VOCODER_IM2COL=f16 switches to the stock
    // (faster, ~1e-3 error) conv path for fast-preview benchmarks.
    static const char* im2col_mode = getenv("DS_VOCODER_IM2COL");
    // f16 im2col is ~6e-5 off the strict f32 path but much faster on Vulkan; DS_VOCODER_IM2COL=f32
    // forces the red-line reference path on any backend.
    const bool fast_conv = im2col_mode ? (std::strcmp(im2col_mode, "f32") != 0) : g_fast_conv;
    ggml_tensor* y;
    if (fast_conv) {
        y = ggml_conv_1d(c.ctx, W, x, 1, pad, dil);
        y = ggml_reshape_3d(c.ctx, y, y->ne[0], y->ne[1], 1);
    } else {
        ggml_tensor* im2col = ggml_im2col_fast_1d(c.ctx, W, x, 1, pad, dil, GGML_TYPE_F32, 1);
        y = ggml_mul_mat(c.ctx,
            ggml_reshape_2d(c.ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]),
            ggml_reshape_2d(c.ctx, W, W->ne[0] * W->ne[1], W->ne[2]));
        y = ggml_reshape_3d(c.ctx, y, im2col->ne[1], W->ne[2], im2col->ne[2]);
    }
    ggml_tensor* b = ggml_reshape_2d(c.ctx, B, 1, B->ne[0]);
    return ggml_add(c.ctx, y, b);
}

ggml_tensor* conv_transpose1d(GraphCtx& c, const std::string& name, ggml_tensor* x, int stride,
                              int pad, std::string* err) {
    ggml_tensor* W = g_req(c, name + ".weight", err);
    ggml_tensor* B = g_req(c, name + ".bias", err);
    if (!W || !B) return nullptr;
    if (getenv("DS_VOCODER_DEBUG")) {
        std::printf("[voc] tconv %-20s x=[%ld,%ld] w=[%ld,%ld,%ld] s=%d p=%d\n", name.c_str(),
                    (long)x->ne[0], (long)x->ne[1], (long)W->ne[0], (long)W->ne[1], (long)W->ne[2],
                    stride, pad);
        std::fflush(stdout);
    }
    // x: [T, C] -> [T, C, 1]
    ggml_tensor* x3 = ggml_reshape_3d(c.ctx, x, x->ne[0], x->ne[1], 1);
    ggml_tensor* y3 = ggml_conv_transpose_1d_ext(c.ctx, W, x3, stride, pad, 1, 0, 1);
    ggml_tensor* y = ggml_reshape_2d(c.ctx, y3, y3->ne[0], y3->ne[1]);
    ggml_tensor* b = ggml_reshape_2d(c.ctx, B, 1, B->ne[0]);
    return ggml_add(c.ctx, y, b);
}

ggml_tensor* leaky(ggml_context* ctx, ggml_tensor* x, float slope) {
    return ggml_leaky_relu(ctx, x, slope, false);
}

// SourceModuleHnNSF.fastsinegen (mini_nsf path): fundamental sine at source_sr with
// per-frame linear phase increments; result is [1, 1, T * upp].
std::vector<float> fastsinegen(const std::vector<float>& f0, int T, int upp, float source_sr) {
    std::vector<float> rad((size_t)T * upp);
    for (int t = 0; t < T; t++) {
        const double s0 = (double)f0[t] / source_sr;
        const double s1 = (t + 1 < T) ? (double)f0[t + 1] / source_sr : s0;
        const double ds0 = (t + 1 < T) ? (s1 - s0) : 0.0;
        for (int n = 1; n <= upp; n++) {
            rad[(size_t)t * upp + (n - 1)] =
                (float)(s0 * n + 0.5 * ds0 * n * (n - 1) / upp);
        }
    }
    // rad2 = fmod(last harmonic phase + 0.5, 1) - 0.5; cumulative phase offset per frame
    std::vector<float> rad_acc(T);
    double acc = 0.0;
    for (int t = 0; t < T; t++) {
        const double last = rad[(size_t)t * upp + (upp - 1)];
        double r2 = std::fmod(last + 0.5, 1.0) - 0.5;
        acc = std::fmod(acc + r2, 1.0);
        rad_acc[t] = (float)acc;
    }
    for (int t = 0; t < T; t++) {
        const float shift = (t > 0) ? rad_acc[t - 1] : 0.0f;
        for (int n = 0; n < upp; n++) rad[(size_t)t * upp + n] += shift;
    }
    std::vector<float> sines(rad.size());
    constexpr double two_pi = 6.283185307179586;
    for (size_t i = 0; i < rad.size(); i++) sines[i] = (float)std::sin(two_pi * rad[i]);
    return sines;
}

} // namespace

bool VocoderStage::load(const std::string& model_dir, Backend* backend, const Config& cfg,
                        std::string* err) {
    backend_ = backend;
    cfg_ = cfg;
    std::string bname = backend->name();
    for (auto& ch : bname) ch = (char)std::tolower((unsigned char)ch);
    fast_im2col_ = bname.find("vulkan") != std::string::npos;
    mod_ = ModuleFile::load(model_dir + "/vocoder.gguf", backend->handle(), backend->buft(), err);
    if (!mod_) return false;
    std::ifstream f(model_dir + "/vocoder_config.json");
    if (!f) { if (err) *err = "vocoder_config.json missing"; return false; }
    std::string js((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    // minimal json field extraction (no external dependency in this file)
    auto geti = [&](const char* key, int def) {
        const std::string pat = std::string("\"") + key + "\":";
        size_t p = js.find(pat);
        if (p == std::string::npos) return def;
        return std::atoi(js.c_str() + p + pat.size());
    };
    auto getf = [&](const char* key, float def) {
        const std::string pat = std::string("\"") + key + "\":";
        size_t p = js.find(pat);
        if (p == std::string::npos) return def;
        return (float)std::atof(js.c_str() + p + pat.size());
    };
    auto get_arr = [&](const char* key, std::vector<int>* out) {
        const std::string pat = std::string("\"") + key + "\":";
        size_t p = js.find(pat);
        if (p == std::string::npos) return;
        p = js.find('[', p);
        if (p == std::string::npos) return;
        out->clear();
        p++;
        while (p < js.size() && js[p] != ']') {
            while (p < js.size() && (js[p] == ' ' || js[p] == '\n' || js[p] == ',')) p++;
            if (p < js.size() && js[p] != ']') out->push_back(std::atoi(js.c_str() + p));
            while (p < js.size() && js[p] != ',' && js[p] != ']') p++;
            if (p < js.size() && js[p] == ',') p++;
        }
    };
    vcfg_.sampling_rate = geti("sampling_rate", 44100);
    vcfg_.hop_size = geti("hop_size", 512);
    vcfg_.num_mels = geti("num_mels", 128);
    vcfg_.upp = geti("upp", 64);
    vcfg_.source_sr = getf("source_sr", 5512.5f);
    get_arr("upsample_rates", &vcfg_.upsample_rates);
    get_arr("upsample_kernel_sizes", &vcfg_.upsample_kernel_sizes);
    get_arr("resblock_kernel_sizes", &vcfg_.resblock_kernel_sizes);
    if (vcfg_.upsample_rates.empty() || vcfg_.upsample_kernel_sizes.empty()) {
        if (err) *err = "vocoder config parse failed";
        return false;
    }
    return true;
}

bool VocoderStage::run(const VocoderInputs& in, std::vector<float>* wav, std::string* err) {
    g_fast_conv = fast_im2col_;
    const int T = in.n_frames;
    const int M = vcfg_.num_mels;
    if (T <= 0 || (int)in.mel.size() != T * M || (int)in.f0.size() != T) {
        if (err) *err = "invalid vocoder inputs";
        return false;
    }
    const int upp = vcfg_.upp;
    std::vector<float> sines = fastsinegen(in.f0, T, upp, vcfg_.source_sr);
    const int src_len = (int)sines.size();

    ggml_init_params ip = { 512ull * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) { if (err) *err = "ggml_init failed"; return false; }
    GraphCtx c; c.ctx = ctx; c.mod = mod_.get(); c.cfg = &cfg_; c.prefix = "";

    const char* dump_dir = getenv("DS_VOCODER_DUMP");
    std::vector<std::pair<std::string, ggml_tensor*>> dumps;
    auto dump = [&](const char* nm, ggml_tensor* t) {
        if (!dump_dir) return;
        ggml_set_output(t);
        dumps.emplace_back(nm, t);
    };
    ggml_tensor* i_mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, M);
    ggml_set_input(i_mel);
    ggml_tensor* i_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, src_len, 1);
    ggml_set_input(i_src);

    ggml_tensor* x = conv1d(c, "conv_pre", i_mel, 3, err);
    if (!x) { ggml_free(ctx); return false; }
    dump("conv_pre", x);
    const int n_ups = (int)vcfg_.upsample_rates.size();
    const int n_kern = (int)vcfg_.resblock_kernel_sizes.size();
    std::vector<ggml_tensor*> rb_taps;  // unused, keep graph alive
    for (int i = 0; i < n_ups; i++) {
        x = leaky(ctx, x, LRELU_SLOPE);
        const int u = vcfg_.upsample_rates[i];
        const int k = vcfg_.upsample_kernel_sizes[i];
        x = conv_transpose1d(c, "ups." + std::to_string(i), x, u, (k - u) / 2, err);
        if (!x) { ggml_free(ctx); return false; }
        dump(("up" + std::to_string(i)).c_str(), x);
        if (i == 1) {
            ggml_tensor* src_conv = conv1d(c, "source_conv", i_src, 0, err);
            if (!src_conv) { ggml_free(ctx); return false; }
            if (src_conv->ne[0] != x->ne[0]) {
                if (err) *err = "vocoder source/x length mismatch";
                ggml_free(ctx);
                return false;
            }
            x = ggml_add(ctx, x, src_conv);
            dump("up1_src", x);
        }
        ggml_tensor* xs = nullptr;
        for (int j = 0; j < n_kern; j++) {
            const std::string p = "resblocks." + std::to_string(i * n_kern + j);
            const std::vector<int>& dil = vcfg_.resblock_dilation_sizes.empty()
                                              ? std::vector<int>{1, 3, 5}
                                              : vcfg_.resblock_dilation_sizes[j];
            ggml_tensor* h = x;
            for (int q = 0; q < 3; q++) {
                const std::string c1 = p + ".convs1." + std::to_string(q);
                const std::string c2 = p + ".convs2." + std::to_string(q);
                ggml_tensor* xt = leaky(ctx, h, LRELU_SLOPE);
                xt = conv1d(c, c1, xt, (vcfg_.resblock_kernel_sizes[j] - 1) * dil[q] / 2,
                            err, dil[q]);
                if (!xt) { ggml_free(ctx); return false; }
                xt = leaky(ctx, xt, LRELU_SLOPE);
                xt = conv1d(c, c2, xt, (vcfg_.resblock_kernel_sizes[j] - 1) / 2, err);
                if (!xt) { ggml_free(ctx); return false; }
                h = ggml_add(ctx, xt, h);
            }
            xs = xs ? ggml_add(ctx, xs, h) : h;
        }
        x = ggml_scale(ctx, xs, 1.0f / (float)n_kern);
        dump(("res" + std::to_string(i)).c_str(), x);
    }
    x = leaky(ctx, x, 0.01f);
    x = conv1d(c, "conv_post", x, 3, err);
    if (!x) { ggml_free(ctx); return false; }
    dump("conv_post", x);
    x = ggml_tanh(ctx, x);
    ggml_set_output(x);

    // ggml tensors are ne0-fastest: the [T, C] conv layout wants mel_cm[c*T + t], while the
    // caller provides row-major [t*C + c]; transpose on the host.
    std::vector<float> mel_cm((size_t)T * M);
    for (int t = 0; t < T; t++)
        for (int m = 0; m < M; m++) mel_cm[(size_t)m * T + t] = in.mel[(size_t)t * M + m];
    std::vector<float> out;
    GraphFeeds feeds = {
        {i_mel, {mel_cm.data(), mel_cm.size() * sizeof(float)}},
        {i_src, {sines.data(), sines.size() * sizeof(float)}},
    };
    if (!g_run_graph(backend_, ctx, x, &out, feeds, "vocoder", err, &dumps, dump_dir)) {
        ggml_free(ctx);
        return false;
    }
    ggml_free(ctx);
    // out holds [T_out, 1]; flatten
    *wav = std::move(out);
    return true;
}

} // namespace ds
