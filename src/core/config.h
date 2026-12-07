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

    // duration
    std::string dur_type    = "rel";
    int   dur_hidden        = 256;
    int   dur_blocks        = 4;
    int   dur_heads         = 4;
    int   dur_radius        = 8;
    int   dur_ffn_mult      = 4;
    bool  dur_use_pos_embed = true;
    int   dur_pos_max       = 8;

    bool load(const std::string& path, std::string* err);
};

} // namespace ds
