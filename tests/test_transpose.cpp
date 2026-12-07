#include <cstdio>
#include <vector>
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

int main() {
    const int C = 12, T = 5, Dh = 4;
    std::vector<float> data((size_t)3 * C * T);
    for (int i = 0; i < 3 * C * T; i++) data[i] = (float)i;
    ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * C, T);
    ggml_set_input(x);
    ggml_tensor* v = ggml_view_2d(ctx, x, Dh, T, (size_t)3 * C * sizeof(float), (size_t)(2 * C) * sizeof(float));
    ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, v));
    ggml_set_output(vt);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, vt);
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_tensor_set(x, data.data(), 0, data.size() * 4);
    ggml_backend_graph_compute(be, gf);
    std::vector<float> out((size_t)T * Dh);
    ggml_backend_tensor_get(vt, out.data(), 0, out.size() * 4);
    std::printf("expect vt[t][dh] (flat = t + dh*T) = data[2C + dh + t*3C]\n");
    for (int t = 0; t < 3; t++) {
        std::printf("t=%d got:", t);
        for (int dh = 0; dh < Dh; dh++) std::printf(" %.0f", out[t + dh * T]);
        std::printf("  exp:");
        for (int dh = 0; dh < Dh; dh++) std::printf(" %.0f", data[2 * C + dh + t * 3 * C]);
        std::printf("\n");
    }
    ggml_gallocr_free(ga); ggml_backend_free(be); ggml_free(ctx);
    return 0;
}
