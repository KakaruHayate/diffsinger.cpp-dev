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

    // shared flags
    bool  use_spk_id        = true;

    // pitch (variance model)
    int   pitch_repeat_bins = 64;
    float pitch_norm_min    = -8.0f;
    float pitch_norm_max    = 8.0f;
    float pitch_clip_min    = -12.0f;
    float pitch_clip_max    = 12.0f;
    int   pitch_steps       = 20;
    bool  pitch_use_expr    = true;
    bool  use_glide_embed   = false;
    float midi_smooth_width = 0.06f;
    int   melody_hidden     = 128;
    int   melody_layers     = 4;
    int   sample_rate       = 44100;
    int   hop_size          = 512;

    // variance (variance model)
    std::vector<std::string> variance_prediction_list;
    int   variance_repeat_bins = 24;   // per feature
    int   variance_steps       = 20;
    std::vector<float> variance_clip_min;
    std::vector<float> variance_clip_max;
    std::vector<float> variance_range_min;   // normalization ranges (train)
    std::vector<float> variance_range_max;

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
    bool  cache_dit_enable  = false;
    int   cache_dit_fn      = 8;
    float cache_dit_threshold = 0.02f;
    int   cache_dit_warmup  = 8;

    bool load(const std::string& path, std::string* err);
};

} // namespace ds



