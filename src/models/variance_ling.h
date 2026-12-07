#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "core/module_file.h"

namespace ds {

// Phoneme-mode variance linguistic encoder (FastSpeech2Variance without duration prediction).
class VarianceLinguisticStage {
public:
    bool load(const std::string& model_dir, Backend* backend, const Config& cfg, std::string* err);
    bool run(const std::vector<int32_t>& tokens, const std::vector<int32_t>& languages,
             const std::vector<int32_t>& ph_dur, std::vector<float>* enc_out, int* n_tokens,
             std::string* err);

private:
    Backend*     backend_ = nullptr;
    Config       cfg_;
    std::unique_ptr<ModuleFile> mod_;
    std::string  prefix_ = "";
};

} // namespace ds

