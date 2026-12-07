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
    auto geti = [&](const json& o, const char* k, int def) { return o.contains(k) ? o[k].get<int>() : def; };
    auto getf = [&](const json& o, const char* k, float def) { return o.contains(k) ? o[k].get<float>() : def; };
    auto getb = [&](const json& o, const char* k, bool def) { return o.contains(k) ? o[k].get<bool>() : def; };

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
        const auto& fl = j["flags"];
        use_lang_id          = getb(fl, "use_lang_id", use_lang_id);
        use_spk_id           = getb(fl, "use_spk_id", use_spk_id);
        use_stretch_embed    = getb(fl, "use_stretch_embed", use_stretch_embed);
        use_variance_scaling = getb(fl, "use_variance_scaling", use_variance_scaling);
        if (fl.contains("f0_embed_type")) f0_embed_type = fl["f0_embed_type"].get<std::string>();
        if (fl.contains("variance_embed_list")) {
            variance_embed_list = fl["variance_embed_list"].get<std::vector<std::string>>();
        }
    }
    if (j.contains("duration")) {
        const auto& d = j["duration"];
        dur_type          = d.value("type", dur_type);
        dur_hidden        = geti(d, "hidden_size", dur_hidden);
        dur_blocks        = geti(d, "blocks", dur_blocks);
        dur_heads         = geti(d, "heads", dur_heads);
        dur_radius        = geti(d, "radius", dur_radius);
        dur_ffn_mult      = geti(d, "ffn_mult", dur_ffn_mult);
        dur_use_pos_embed = getb(d, "use_pos_embed", dur_use_pos_embed);
    }
    if (j.contains("acoustic")) {
        const auto& a = j["acoustic"];
        t_start           = getf(a, "t_start", t_start);
        time_scale_factor = getf(a, "time_scale_factor", time_scale_factor);
        acoustic_steps    = geti(a, "steps_default", acoustic_steps);
        if (a.contains("spec_min") && !a["spec_min"].is_null()) {
            const auto& sm = a["spec_min"];
            if (sm.is_array() && !sm.empty()) spec_min = sm[0].get<float>();
            else if (sm.is_number()) spec_min = sm.get<float>();
        }
        if (a.contains("spec_max") && !a["spec_max"].is_null()) {
            const auto& sm = a["spec_max"];
            if (sm.is_array() && !sm.empty()) spec_max = sm[0].get<float>();
            else if (sm.is_number()) spec_max = sm.get<float>();
        }
        if (a.contains("backbone")) {
            acoustic_channels = geti(a["backbone"], "channels", acoustic_channels);
            acoustic_layers   = geti(a["backbone"], "layers", acoustic_layers);
            acoustic_kernel   = geti(a["backbone"], "kernel", acoustic_kernel);
        }
        if (a.contains("aux")) {
            aux_channels = geti(a["aux"], "channels", aux_channels);
            aux_layers   = geti(a["aux"], "layers", aux_layers);
            aux_kernel   = geti(a["aux"], "kernel", aux_kernel);
        }
        if (a.contains("augmentation")) {
            const auto& aug = a["augmentation"];
            if (aug.contains("shift_range")) {
                shift_min = aug["shift_range"][0].get<float>();
                shift_max = aug["shift_range"][1].get<float>();
            }
            if (aug.contains("speed_range")) {
                speed_min = aug["speed_range"][0].get<float>();
                speed_max = aug["speed_range"][1].get<float>();
            }
        }
    }
    if (j.contains("mel")) {
        mel_bins = geti(j["mel"], "num_mel_bins", mel_bins);
    }
    log_info("config: hidden=%d layers=%d heads=%d dur=%d/%d acoustic aux=%d/%d mel=%d",
             hidden_size, enc_layers, num_heads, dur_blocks, dur_heads, aux_channels, aux_layers, mel_bins);
    return true;
}

} // namespace ds


