#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "diffsinger/diffsinger.h"
#include "core/backend.h"
#include "core/config.h"
#include "models/acoustic.h"
#include "models/duration.h"
#include "models/pitch.h"
#include "models/variance.h"
#include "models/variance_ling.h"
#include "models/vocoder.h"

namespace ds {

// duration -> variance -> acoustic chain (pitch model is not part of the acoustic path).
struct RenderInputs {
    std::vector<int32_t> tokens, languages, word_div, word_dur, ph_midi;
    std::vector<float>   f0, gender, velocity, spk;
    int n_frames = 0;              // expected total frames (sum of word_dur)
    float depth = 0.0f;            // acoustic reflow depth (0 -> config)
    int steps = 0;                 // acoustic steps (0 -> config)
    int cache_dit_fn = 0;          // 0/1 = off, >1 = cache-dit with this fn
    uint32_t seed = 0;
};


class Engine {
public:
    bool create(const std::string& model_dir, const ds_options& opts, std::string* err);
    bool run_duration(const DurationInputs& in, DurationOutputs* out, std::string* err);
    bool run_acoustic(const AcousticInputs& in, float depth, int steps, const float* noise,
                      uint32_t seed, std::vector<float>* mel, int* n_frames, std::string* err);
    bool run_pitch(const PitchInputs& in, const float* noise, uint32_t seed, PitchOutputs* out,
                   std::string* err);
    bool run_variance(const VarianceInputs& in, const float* noise, uint32_t seed,
                      VarianceOutputs* out, std::string* err);
    bool render_mel(const RenderInputs& in, std::vector<float>* mel, int* n_frames,
                    int* n_mel_bins, std::string* err);
    bool vocode(const std::vector<float>& mel, const std::vector<float>& f0, int n_frames,
                std::vector<float>* wav, std::string* err);

private:
    bool ensure_duration(std::string* err);
    bool ensure_vling(std::string* err);
    bool ensure_pitch(std::string* err);
    bool ensure_variance(std::string* err);
    bool ensure_acoustic(std::string* err);
    bool ensure_vocoder(std::string* err);

    std::string backend_kind_;
    int         n_threads_ = 16;
    std::string model_dir_;
    Config      cfg_;
    std::unique_ptr<Backend> backend_;
    DurationStage duration_;
    bool          has_duration_ = false;
    AcousticStage acoustic_;
    bool          has_acoustic_ = false;
    VarianceLinguisticStage vling_;
    bool          has_vling_ = false;
    PitchStage    pitch_;
    bool          has_pitch_ = false;
    VarianceStage variance_;
    bool          has_variance_ = false;
    VocoderStage  vocoder_;
    bool          has_vocoder_ = false;
    bool          duration_loaded_ = false;
    bool          vling_loaded_ = false;
    bool          pitch_loaded_ = false;
    bool          variance_loaded_ = false;
    bool          acoustic_loaded_ = false;
    bool          vocoder_loaded_ = false;
};

} // namespace ds




