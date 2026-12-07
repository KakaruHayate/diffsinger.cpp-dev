#pragma once

#include <string>
#include <memory>

#include "ggml.h"
#include "ggml-backend.h"

namespace ds {

// One ggml backend instance (CPU or Vulkan) plus its default buffer type.
class Backend {
public:
    static std::unique_ptr<Backend> create(const std::string& kind, int n_threads, std::string* err);

    ~Backend();
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    ggml_backend_t        handle() const { return backend_; }
    ggml_backend_buffer_type_t buft() const { return buft_; }
    const std::string&    name() const { return name_; }
    bool                  is_cpu() const { return is_cpu_; }

private:
    Backend() = default;
    ggml_backend_t             backend_ = nullptr;
    ggml_backend_buffer_type_t buft_    = nullptr;
    ggml_threadpool_t          tpool_   = nullptr;
    std::string                name_;
    bool                       is_cpu_ = false;
};

} // namespace ds
