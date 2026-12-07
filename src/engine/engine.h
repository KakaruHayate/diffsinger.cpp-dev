#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "diffsinger/diffsinger.h"
#include "core/backend.h"
#include "core/config.h"
#include "models/acoustic.h"
#include "models/duration.h"

namespace ds {

class Engine {
public:
    bool create(const std::string& model_dir, const ds_options& opts, std::string* err);
    bool run_duration(const DurationInputs& in, DurationOutputs* out, std::string* err);
    bool run_acoustic(const AcousticInputs& in, float depth, int steps, const float* noise,
                      uint32_t seed, std::vector<float>* mel, int* n_frames, std::string* err);

private:
    std::string backend_kind_;
    int         n_threads_ = 16;
    std::string model_dir_;
    Config      cfg_;
    std::unique_ptr<Backend> backend_;
    DurationStage duration_;
    bool          has_duration_ = false;
    AcousticStage acoustic_;
    bool          has_acoustic_ = false;
};

} // namespace ds



