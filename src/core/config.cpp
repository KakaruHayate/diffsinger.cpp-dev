#include "core/config.h"

#include <fstream>

#include "common/log.h"
#include "nlohmann/json.hpp"

namespace ds {

using nlohmann::json;

bool Config::load(const std::string& path, std::string* err) {
    std::ifstream f(path);
    if (!f) {
        if (err) *err = "cannot open config: " + path;
        return false;
    }
    json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        if (err) *err = std::string("config parse error: ") + e.what();
        return false;
    }
    auto geti = [&](const json& o, const char* k, int def) {
        return o.contains(k) ? o[k].get<int>() : def;
    };
    auto getf = [&](const json& o, const char* k, float def) {
        return o.contains(k) ? o[k].get<float>() : def;
    };
    auto getb = [&](const json& o, const char* k, bool def) {
        return o.contains(k) ? o[k].get<bool>() : def;
    };

    if (j.contains("arch")) {
        const auto& a = j["arch"];
        hidden_size      = geti(a, "hidden_size", hidden_size);
        enc_layers       = geti(a, "enc_layers", enc_layers);
        enc_ffn_kernel   = geti(a, "enc_ffn_kernel", enc_ffn_kernel);
        num_heads        = geti(a, "num_heads", num_heads);
        rope_theta       = getf(a, "rope_theta", rope_theta);
        rope_interleaved = getb(a, "rope_interleaved", rope_interleaved);
        use_pos_embed    = getb(a, "use_pos_embed", use_pos_embed);
        num_lang         = geti(a, "num_lang", num_lang);
        num_spk          = geti(a, "num_spk", num_spk);
        if (a.contains("cross_lingual_token_idx")) {
            cross_lingual_token_idx = a["cross_lingual_token_idx"].get<std::vector<int>>();
        }
    }
    if (j.contains("flags")) {
        use_lang_id = getb(j["flags"], "use_lang_id", use_lang_id);
    }
    if (j.contains("duration")) {
        const auto& d = j["duration"];
        dur_type        = d.value("type", dur_type);
        dur_hidden      = geti(d, "hidden_size", dur_hidden);
        dur_blocks      = geti(d, "blocks", dur_blocks);
        dur_heads       = geti(d, "heads", dur_heads);
        dur_radius      = geti(d, "radius", dur_radius);
        dur_ffn_mult    = geti(d, "ffn_mult", dur_ffn_mult);
        dur_use_pos_embed = getb(d, "use_pos_embed", dur_use_pos_embed);
        dur_pos_max     = geti(d, "pos_max", dur_radius);
    }
    log_info("config: hidden=%d layers=%d heads=%d rope_theta=%.1f dur=%d blocks %d heads radius=%d",
             hidden_size, enc_layers, num_heads, rope_theta, dur_hidden, dur_blocks, dur_heads, dur_radius);
    return true;
}

} // namespace ds
