#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

// Reads emb.f32 (384 x T, channel-major), applies ggml_norm + affine, writes ln_out.f32 and
// prints a few numbers for comparison with numpy.
int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : nullptr;
    const int C = 384, T = 60;
    std::vector<float> data((size_t)C * T);
    if (path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) { std::printf("open failed\n"); return 1; }
        std::fread(data.data(), sizeof(float), data.size(), f);
        std::fclose(f);
    } else {
        for (size_t i = 0; i < data.size(); i++) data[i] = (float)((i * 37) % 101) * 0.01f;
    }
    std::vector<float> gamma(C, 1.0f), beta(C, 0.0f);
    // read gamma/beta if provided
    if (argc > 3) {
        FILE* fw = std::fopen(argv[2], "rb"); if (fw) { std::fread(gamma.data(), 4, C, fw); std::fclose(fw); }
        FILE* fb = std::fopen(argv[3], "rb"); if (fb) { std::fread(beta.data(), 4, C, fb); std::fclose(fb); }
    }
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
    ggml_set_input(x);
    ggml_tensor* g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    ggml_set_input(g); ggml_set_input(b);
    ggml_tensor* n = ggml_norm(ctx, x, 1e-12f);
    n = ggml_mul(ctx, n, g);
    n = ggml_add(ctx, n, b);
    ggml_set_output(n);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, n);
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(x, data.data(), 0, data.size() * 4);
    ggml_backend_tensor_set(g, gamma.data(), 0, C * 4);
    ggml_backend_tensor_set(b, beta.data(), 0, C * 4);
    ggml_backend_graph_compute(be, gf);
    std::vector<float> out(data.size());
    ggml_backend_tensor_get(n, out.data(), 0, out.size() * 4);
    FILE* fo = std::fopen("ln_out.f32", "wb");
    std::fwrite(out.data(), 4, out.size(), fo);
    std::fclose(fo);
    std::printf("t=0 first 6: x:");
    for (int c = 0; c < 6; c++) std::printf(" %.5f", data[c]);
    std::printf("\n            n:");
    for (int c = 0; c < 6; c++) std::printf(" %.5f", out[c]);
    std::printf("\n");
    // check first row stats
    float mean = 0, var = 0;
    for (int c = 0; c < C; c++) mean += data[c];
    mean /= C;
    for (int c = 0; c < C; c++) var += (data[c] - mean) * (data[c] - mean);
    var /= C;
    std::printf("row0 mean=%.6f var=%.6f; out mean=", mean, var);
    float om = 0; for (int c = 0; c < C; c++) om += out[c]; std::printf("%.6f\n", om / C);
    ggml_gallocr_free(ga);
    ggml_backend_free(be);
    ggml_free(ctx);
    return 0;
}
