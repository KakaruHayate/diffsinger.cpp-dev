#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "core/module_file.h"

namespace ds {

struct DurationInputs {
    std::vector<int32_t> tokens;      // [T]
    std::vector<int32_t> languages;   // [T] (may be empty)
    std::vector<int32_t> word_div;    // [W]
    std::vector<int32_t> word_dur;    // [W]
    std::vector<int32_t> ph_midi;     // [T]
    std::vector<float>   spk_embed;   // [C] (may be empty)
};

struct DurationOutputs {
    std::vector<float>   ph_dur;         // [T] continuous, per-phoneme relative duration
    std::vector<int32_t> ph_dur_frames;  // [T] integer frames
};

// Duration stage: linguistic encoder (word mode) + attention duration predictor.
class DurationStage {
public:
    bool load(const std::string& model_dir, Backend* backend, const Config& cfg, std::string* err);
    bool run(const DurationInputs& in, DurationOutputs* out, std::string* err);
    bool uses_language_ids() const { return cfg_.use_lang_id; }
    int  hidden_size() const { return cfg_.hidden_size; }

private:
    bool compute_ph_dur(const DurationInputs& in, const float* logits, DurationOutputs* out);

    Backend*     backend_ = nullptr;
    Config       cfg_;
    std::unique_ptr<ModuleFile> ling_;
    std::unique_ptr<ModuleFile> dur_;
    // per-block relative bias, [blocks][heads * window]
    std::vector<std::vector<float>> rel_bias_;
};

} // namespace ds
