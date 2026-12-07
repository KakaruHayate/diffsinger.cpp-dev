#pragma once

#include <string>
#include <vector>

namespace ds {

// model_config.json (HF-style config) - the single source of truth for non-weight settings.
struct Config {
    // arch
    int   hidden_size       = 384;
    int   enc_layers        = 4;
    int   enc_ffn_kernel    = 3;
    int   num_heads         = 2;
    float rope_theta        = 1000.0f;
    bool  rope_interleaved  = false;
    bool  use_pos_embed     = true;
    int   num_lang          = 4;
    int   num_spk           = 50;
    bool  use_lang_id       = true;
    std::vector<int> cross_lingual_token_idx;

    // flags
    bool  use_stretch_embed      = true;
    bool  use_variance_scaling   = true;
    std::string f0_embed_type    = "continuous";
    std::vector<std::string> variance_embed_list;

    // duration
    std::string dur_type    = "rel";
    int   dur_hidden        = 256;
    int   dur_blocks        = 4;
    int   dur_heads         = 4;
    int   dur_radius        = 8;
    int   dur_ffn_mult      = 4;
    bool  dur_use_pos_embed = true;

    // acoustic
    int   mel_bins          = 128;
    int   aux_channels      = 512;
    int   aux_layers        = 6;
    int   aux_kernel        = 7;
    float spec_min          = -12.0f;
    float spec_max          = 0.0f;
    float t_start           = 0.4f;
    float time_scale_factor = 1000.0f;
    float shift_min         = -5.0f;
    float shift_max         = 5.0f;
    float speed_min         = 0.5f;
    float speed_max         = 2.0f;
    int   acoustic_steps    = 20;
    int   acoustic_channels = 1024;
    int   acoustic_layers   = 6;
    int   acoustic_kernel   = 31;

    bool load(const std::string& path, std::string* err);
};

} // namespace ds

