#include "core/backend.h"

#include "common/log.h"
#include "ggml-cpu.h"

#include <cstring>

namespace ds {

std::unique_ptr<Backend> Backend::create(const std::string& kind, int n_threads, std::string* err) {
    static bool loaded = false;
    if (!loaded) {
        ggml_backend_load_all();
        loaded = true;
    }

    const bool want_cpu = (kind == "cpu");
    ggml_backend_dev_t dev = nullptr;
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto ty = ggml_backend_dev_type(d);
        if (want_cpu) {
            if (ty == GGML_BACKEND_DEVICE_TYPE_CPU) { dev = d; break; }
        } else {
            if (ty == GGML_BACKEND_DEVICE_TYPE_GPU || ty == GGML_BACKEND_DEVICE_TYPE_IGPU) { dev = d; break; }
        }
    }
    if (!dev) {
        if (want_cpu) {
            if (err) *err = "no CPU backend device available";
            return nullptr;
        }
        log_warn("no GPU backend available, falling back to CPU");
        for (size_t i = 0; i < n_dev; i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) { dev = d; break; }
        }
        if (!dev) {
            if (err) *err = "no usable ggml backend device";
            return nullptr;
        }
    }

    std::unique_ptr<Backend> b(new Backend());
    b->backend_ = ggml_backend_dev_init(dev, nullptr);
    if (!b->backend_) {
        if (err) *err = "ggml_backend_dev_init failed";
        return nullptr;
    }
    b->is_cpu_ = (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU);
    b->name_   = ggml_backend_name(b->backend_);
    b->buft_   = ggml_backend_get_default_buffer_type(b->backend_);
    if (b->is_cpu_ && n_threads > 0) {
        ggml_backend_cpu_set_n_threads(b->backend_, n_threads);
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
        b->tpool_ = ggml_threadpool_new(&tpp);
        if (b->tpool_) {
            ggml_backend_cpu_set_threadpool(b->backend_, b->tpool_);
        }
    }
    log_info("backend=%s threads=%d", b->name_.c_str(), n_threads);
    return b;
}

Backend::~Backend() {
    // Order matters: backend first (it may reference the pool), then pool.
    if (backend_) ggml_backend_free(backend_);
    if (tpool_)   ggml_threadpool_free(tpool_);
}

} // namespace ds
