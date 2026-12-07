#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "core/module_file.h"
#include "models/lynxnet2.h"

namespace ds {

struct VarianceInputs {
    std::vector<int32_t> tokens;     // [T_ph]
    std::vector<int32_t> ph_dur;     // [T_ph]
    std::vector<int32_t> languages;  // [T_ph] (nullable)
    std::vector<float>   pitch;      // [T] previous/current pitch curve (MIDI)
    std::vector<float>   values;     // [F, T] channel-major (F = features, energy order)
    std::vector<int32_t> retake;     // [F, T] channel-major (1 = regenerate)
    std::vector<float>   spk;        // [C]
    std::vector<float>   enc_out;    // [C, T_ph]
    std::vector<float>   noise;      // [F*R, T] channel-major
};

struct VarianceOutputs {
    std::vector<float>   pred;       // [F, T] channel-major
    std::vector<float>   var_cond;   // [C, T]
    int n_frames = 0;
};

class VarianceStage {
public:
    bool load(const std::string& model_dir, Backend* backend, const Config& cfg, std::string* err);
    bool run(const VarianceInputs& in, VarianceOutputs* out, std::string* err);
    int  n_features() const { return (int)cfg_.variance_prediction_list.size(); }

private:
    Backend*     backend_ = nullptr;
    Config       cfg_;
    std::unique_ptr<ModuleFile> mod_;
    LynxNet2     velocity_;
};

} // namespace ds

