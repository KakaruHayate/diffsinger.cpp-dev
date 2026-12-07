#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/config.h"
#include "core/module_file.h"

namespace ds {

struct VocoderInputs {
    std::vector<float> mel;   // [n_frames * num_mels] row-major [T,128]
    std::vector<float> f0;    // [n_frames] Hz (0 = unvoiced)
    int n_frames = 0;
};

struct VocoderConfig {
    int sampling_rate = 44100;
    int hop_size = 512;
    int num_mels = 128;
    int source_sr_int = 5512;         // float in json; only used as float
    float source_sr = 5512.5f;
    int upp = 64;
    std::vector<int> upsample_rates;
    std::vector<int> upsample_kernel_sizes;
    int upsample_initial_channel = 512;
    std::vector<int> resblock_kernel_sizes;
    std::vector<std::vector<int>> resblock_dilation_sizes;
    bool mini_nsf = true;
};

class VocoderStage {
public:
    bool load(const std::string& model_dir, Backend* backend, const Config& cfg, std::string* err);
    bool run(const VocoderInputs& in, std::vector<float>* wav, std::string* err);

private:
    Backend*     backend_ = nullptr;
    Config       cfg_;
    VocoderConfig vcfg_;
    std::unique_ptr<ModuleFile> mod_;
    bool fast_im2col_ = false;   // Vulkan: stock F16 im2col is faster and accurate enough
};

} // namespace ds
