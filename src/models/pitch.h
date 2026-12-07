#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "core/module_file.h"
#include "models/lynxnet2.h"

namespace ds {

struct PitchInputs {
    std::vector<int32_t> tokens;     // [T_ph]
    std::vector<int32_t> ph_dur;     // [T_ph]
    std::vector<int32_t> languages;  // [T_ph] (nullable)
    std::vector<int32_t> note_rest;  // [T_n] 0/1
    std::vector<int32_t> note_dur;   // [T_n]
    std::vector<int32_t> retake;     // [T] 0/1 (1 = regenerate)
    std::vector<float>   note_midi;  // [T_n] float, negative = padding
    std::vector<float>   pitch;      // [T] previous take (MIDI)
    std::vector<float>   expr;       // [T]
    std::vector<float>   spk;        // [C] (nullable)
    std::vector<float>   enc_out;    // [C, T_ph] from VarianceLinguisticStage
    std::vector<float>   noise;      // [repeat_bins, T] (nullable -> error for now)
};

struct PitchOutputs {
    std::vector<float>   pitch_pred;  // [T] absolute MIDI
    std::vector<float>   pitch_cond;  // [C,T] (debug/parity)
    std::vector<float>   base_pitch;  // [T]
    std::vector<float>   ref_delta;   // [T]
    std::vector<int32_t> retake_f;    // [T]
    int n_frames = 0;
};

class PitchStage {
public:
    bool load(const std::string& model_dir, Backend* backend, const Config& cfg, std::string* err);
    bool run(const PitchInputs& in, PitchOutputs* out, std::string* err);

private:
    bool run_melody(const std::vector<float>& note_midi, const std::vector<int32_t>& note_rest,
                    const std::vector<int32_t>& note_dur, std::vector<float>* melody,
                    std::string* err);

    Backend*     backend_ = nullptr;
    Config       cfg_;
    std::unique_ptr<ModuleFile> mod_;
    LynxNet2     velocity_;
    std::vector<float> retake_embed_;  // [2 * hidden]
};

} // namespace ds

