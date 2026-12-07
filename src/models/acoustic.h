#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "core/module_file.h"
#include "models/lynxnet2.h"

namespace ds {

struct AcousticInputs {
    std::vector<int32_t> tokens;       // [T_ph]
    std::vector<int32_t> languages;    // [T_ph]
    std::vector<int32_t> durations;    // [T_ph] frames
    std::vector<float>   f0;           // [T]
    std::vector<float>   breathiness;  // [T]
    std::vector<float>   voicing;      // [T]
    std::vector<float>   tension;      // [T]
    std::vector<float>   gender;       // [T]
    std::vector<float>   velocity;     // [T]
    std::vector<float>   spk_embed;    // [hidden * T] channel-major
};

// Acoustic stage: fs2 condition network + ConvNeXt aux decoder (+ reflow sampling).
class AcousticStage {
public:
    bool load(const std::string& model_dir, Backend* backend, const Config& cfg, std::string* err);
    bool run_condition(const AcousticInputs& in, std::vector<float>* condition, int* n_frames,
                       std::string* err);
    bool run_aux(const std::vector<float>& condition, int T, std::vector<float>* mel,
                 std::string* err);
    // rectified-flow sampling: mel [mel_bins,T] channel-major; noise same shape
    bool run_reflow(const std::vector<float>& condition, const std::vector<float>& aux_mel,
                    const std::vector<float>& noise, float depth, int steps, int T,
                    std::vector<float>* mel, std::string* err,
                    bool cache_dit = false, int cache_fn = 1, int cache_warmup = 0,
                    float cache_thr = 0.0f);

private:
    Backend*     backend_ = nullptr;
    Config       cfg_;
    std::unique_ptr<ModuleFile> mod_;
    // host-side GRU weights (stretch_embed_rnn)
    std::vector<float> gru_wih_, gru_whh_, gru_bih_, gru_bhh_;
    std::string        prefix_ = "fs2.";
    LynxNet2           velocity_;
};

} // namespace ds


