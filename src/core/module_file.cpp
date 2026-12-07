#include "core/module_file.h"

#include "common/log.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace ds {

std::unique_ptr<ModuleFile> ModuleFile::load(const std::string& path, ggml_backend_t backend,
                                             ggml_backend_buffer_type_t buft, std::string* err) {
    (void)buft;
    std::unique_ptr<ModuleFile> m(new ModuleFile());
    m->path_ = path;

    ggml_context* meta = nullptr;
    gguf_init_params gp = {};
    gp.no_alloc = true;
    gp.ctx      = &meta;
    gguf_context* gf = gguf_init_from_file(path.c_str(), gp);
    if (!gf) {
        if (err) *err = "failed to open GGUF: " + path;
        return nullptr;
    }
    m->ctx_ = meta;
    if (!m->ctx_) {
        if (err) *err = "GGUF has no tensors: " + path;
        gguf_free(gf);
        return nullptr;
    }

    m->buf_ = ggml_backend_alloc_ctx_tensors(m->ctx_, backend);
    if (!m->buf_) {
        if (err) *err = "failed to allocate backend buffer for " + path;
        gguf_free(gf);
        return nullptr;
    }

    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        if (err) *err = "failed to reopen GGUF: " + path;
        gguf_free(gf);
        return nullptr;
    }
    const size_t data_off = gguf_get_data_offset(gf);
    const int64_t n = gguf_get_n_tensors(gf);
    std::vector<char> tmp;
    for (int64_t i = 0; i < n; i++) {
        const char* name = gguf_get_tensor_name(gf, i);
        ggml_tensor* t = ggml_get_tensor(m->ctx_, name);
        if (!t) continue;
        const size_t nb = ggml_nbytes(t);
        tmp.resize(nb);
        if (std::fseek(fp, (long)(data_off + gguf_get_tensor_offset(gf, i)), SEEK_SET) != 0 ||
            std::fread(tmp.data(), 1, nb, fp) != nb) {
            if (err) *err = std::string("failed to read tensor ") + name;
            std::fclose(fp);
            gguf_free(gf);
            return nullptr;
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, nb);
        m->tensors_.emplace(name, t);
        m->bytes_ += nb;
    }
    std::fclose(fp);
    gguf_free(gf);

    log_info("loaded %s: %zu tensors, %.1f MB, buffer=%s", path.c_str(), m->tensors_.size(),
             m->bytes_ / 1e6, ggml_backend_buffer_name(m->buf_));
    return m;
}

ModuleFile::~ModuleFile() {
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
}

ggml_tensor* ModuleFile::get(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : it->second;
}

ggml_tensor* ModuleFile::require(const std::string& name, std::string* err) const {
    ggml_tensor* t = get(name);
    if (!t && err) *err = "missing tensor: " + path_ + ":" + name;
    return t;
}

} // namespace ds
