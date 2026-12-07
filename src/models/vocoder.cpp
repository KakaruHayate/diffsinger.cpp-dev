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

// gsv.cpp-style fused direct conv helpers. Data layout for the whole vocoder graph is
// [T, C] (ne0 = time), matching ggml_conv_direct_1d_fused.
ggml_tensor* conv_fused(GraphCtx& c, const std::string& name, ggml_tensor* x,
                        ggml_tensor* res, int pad, int dil, float leaky_out,
                        float in_scale, float in_slope, std::string* err) {
    ggml_tensor* W = g_req(c, name + ".weight", err);
    ggml_tensor* B = g_req(c, name + ".bias", err);
    if (!W || !B) return nullptr;
    if (getenv("DS_VOCODER_DEBUG")) {
        std::printf("[voc] conv %-22s x=[%ld,%ld] w=[%ld,%ld,%ld] pad=%d dil=%d leaky=%.2f\n",
                    name.c_str(), (long)x->ne[0], (long)x->ne[1], (long)W->ne[0], (long)W->ne[1],
                    (long)W->ne[2], pad, dil, leaky_out);
        std::fflush(stdout);
    }
    return ggml_conv_direct_1d_fused(c.ctx, W, x, B, res, pad, dil, leaky_out, in_scale, in_slope);
}

// Sub-pixel upsampling (gsv.cpp): stride-1 conv on the input grid + phase interleave,
// equivalent to ConvTranspose1d(K, stride) with padding (K-stride)/2.
ggml_tensor* upsample_subpixel(GraphCtx& c, const std::string& name, ggml_tensor* x, int stride,
                               float in_scale, float in_slope, std::string* err) {
    ggml_tensor* W = g_req(c, name + ".weight", err);
    ggml_tensor* B = g_req(c, name + ".bias", err);
    if (!W || !B) return nullptr;
    const int M = (int)W->ne[0];
    const int CS = (int)W->ne[2];
    const int cout = CS / stride;
    const int64_t L = x->ne[0];
    ggml_tensor* y = ggml_conv_direct_1d_fused(c.ctx, W, x, B, nullptr, M / 2, 1, 0.0f,
                                               in_scale, in_slope);
    if (y->ne[0] != L) {
        // symmetric padding may leave M-1 extra rows on the right; keep the first L
        y = ggml_cont(c.ctx, ggml_view_2d(c.ctx, y, L, CS, y->nb[1], 0));
    }
    ggml_tensor* y3 = ggml_reshape_3d(c.ctx, y, L, cout, stride);   // [L, Cout, s]
    ggml_tensor* yp = ggml_permute(c.ctx, y3, 1, 2, 0, 3);          // [s, L, Cout]
    ggml_tensor* yc = ggml_cont(c.ctx, yp);
    return ggml_reshape_2d(c.ctx, yc, L * stride, cout);            // [L*s, Cout]
}

// SourceModuleHnNSF.fastsinegen (mini_nsf path): fundamental sine at source_sr with
// per-frame linear phase increments; result is [T*upp].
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
    fast_im2col_ = false;
    mod_ = ModuleFile::load(model_dir + "/vocoder.gguf", backend->handle(), backend->buft(), err);
    if (!mod_) return false;
    std::ifstream f(model_dir + "/vocoder_config.json");
    if (!f) { if (err) *err = "vocoder_config.json missing"; return false; }
    std::string js((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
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
    // nested int arrays (resblock_dilation_sizes): collect all ints in order
    auto get_nested = [&](const char* key, int rows, int cols) {
        const std::string pat = std::string("\"") + key + "\":";
        size_t p = js.find(pat);
        if (p == std::string::npos) return;
        p = js.find('[', p);
        if (p == std::string::npos) return;
        std::vector<int> vals;
        for (size_t i = p; i < js.size() && vals.size() < (size_t)rows * cols; i++) {
            if (js[i] >= '0' && js[i] <= '9') { vals.push_back(std::atoi(js.c_str() + i)); }
        }
        if ((int)vals.size() == rows * cols) {
            vcfg_.resblock_dilation_sizes.assign(rows, std::vector<int>(cols));
            for (int r = 0; r < rows; r++)
                for (int q = 0; q < cols; q++)
                    vcfg_.resblock_dilation_sizes[r][q] = vals[r * cols + q];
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
    get_nested("resblock_dilation_sizes", (int)vcfg_.resblock_kernel_sizes.size(), 3);
    if (vcfg_.upsample_rates.empty() || vcfg_.upsample_kernel_sizes.empty() ||
        vcfg_.resblock_kernel_sizes.empty()) {
        if (err) *err = "vocoder config parse failed";
        return false;
    }
    if (vcfg_.resblock_dilation_sizes.empty()) {
        vcfg_.resblock_dilation_sizes.assign(vcfg_.resblock_kernel_sizes.size(),
                                             std::vector<int>{1, 3, 5});
    }
    return true;
}

bool VocoderStage::run(const VocoderInputs& in, std::vector<float>* wav, std::string* err) {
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

    // x = leaky(conv_pre(mel)) folded into the conv epilogue
    ggml_tensor* x = conv_fused(c, "conv_pre", i_mel, nullptr, 3, 1, LRELU_SLOPE, 1.0f, 0.0f, err);
    if (!x) { ggml_free(ctx); return false; }
    dump("conv_pre", x);
    const int n_ups = (int)vcfg_.upsample_rates.size();
    const int n_kern = (int)vcfg_.resblock_kernel_sizes.size();
    const float mean_scale = 1.0f / (float)n_kern;
    for (int i = 0; i < n_ups; i++) {
        const int u = vcfg_.upsample_rates[i];
        // entering level i>0 the previous resblock mean still needs /3 and leaky(0.1);
        // both fold into the upsampling conv's input packing
        x = upsample_subpixel(c, "upsub." + std::to_string(i), x, u,
                              i > 0 ? mean_scale : 1.0f, i > 0 ? LRELU_SLOPE : 0.0f, err);
        if (!x) { ggml_free(ctx); return false; }
        dump(("up" + std::to_string(i)).c_str(), x);
        if (i == 1) {
            ggml_tensor* src_conv = conv_fused(c, "source_conv", i_src, nullptr, 0, 1, 0.0f,
                                               1.0f, 0.0f, err);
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
            const int k_j = vcfg_.resblock_kernel_sizes[j];
            const std::vector<int>& dil = vcfg_.resblock_dilation_sizes[j];
            ggml_tensor* h = x;
            for (int q = 0; q < 3; q++) {
                const std::string c1 = p + ".convs1." + std::to_string(q);
                const std::string c2 = p + ".convs2." + std::to_string(q);
                // conv1: in-leaky(h) packed into the kernel, bias + out-leaky fused
                ggml_tensor* y = conv_fused(c, c1, h, nullptr, (k_j / 2) * dil[q], dil[q],
                                            LRELU_SLOPE, 1.0f, LRELU_SLOPE, err);
                if (!y) { ggml_free(ctx); return false; }
                // conv2: bias + residual add (h) fused, no leaky between
                h = conv_fused(c, c2, y, h, k_j / 2, 1, 0.0f, 1.0f, 0.0f, err);
                if (!h) { ggml_free(ctx); return false; }
            }
            xs = xs ? ggml_add(ctx, xs, h) : h;
        }
        x = xs;
        dump(("res" + std::to_string(i)).c_str(), x);
    }
    // conv_post: folds leaky(0.01) on input, /num_kernels, bias and tanh epilogue
    x = conv_fused(c, "conv_post", x, nullptr, 3, 1, -1.0f, mean_scale, 0.01f, err);
    if (!x) { ggml_free(ctx); return false; }
    dump("conv_post", x);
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
    *wav = std::move(out);
    return true;
}

} // namespace ds
