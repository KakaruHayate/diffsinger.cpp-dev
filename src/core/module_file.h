#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

namespace ds {

// A loaded GGUF module: all tensors live in one backend buffer.
class ModuleFile {
public:
    static std::unique_ptr<ModuleFile> load(const std::string& path, ggml_backend_t backend,
                                            ggml_backend_buffer_type_t buft, std::string* err);

    ~ModuleFile();
    ModuleFile(const ModuleFile&) = delete;
    ModuleFile& operator=(const ModuleFile&) = delete;

    ggml_tensor* get(const std::string& name) const;
    ggml_tensor* require(const std::string& name, std::string* err) const;
    size_t       n_tensors() const { return tensors_.size(); }
    size_t       bytes() const { return bytes_; }
    const std::string& path() const { return path_; }

private:
    ModuleFile() = default;
    ggml_context*       ctx_  = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    std::unordered_map<std::string, ggml_tensor*> tensors_;
    size_t              bytes_ = 0;
    std::string         path_;
};

} // namespace ds
