// LYNXNet2 backbone parity test: runs the ggml graph and compares against a torch reference.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/backend.h"
#include "core/module_file.h"
#include "models/lynxnet2.h"

int main(int argc, char** argv) {
    std::string gguf, prefix, input, ref;
    ds::LynxNet2Config cfg;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--gguf") gguf = next();
        else if (a == "--prefix") prefix = next();
        else if (a == "--in-dims") cfg.in_dims = std::atoi(next().c_str());
        else if (a == "--n-feats") cfg.n_feats = std::atoi(next().c_str());
        else if (a == "--channels") cfg.num_channels = std::atoi(next().c_str());
        else if (a == "--layers") cfg.num_layers = std::atoi(next().c_str());
        else if (a == "--kernel") cfg.kernel = std::atoi(next().c_str());
        else if (a == "--hidden") cfg.hidden = std::atoi(next().c_str());
        else if (a == "--glu") cfg.glu = next();
        else if (a == "--input") input = next();
        else if (a == "--ref") ref = next();
    }
    if (gguf.empty() || input.empty() || ref.empty()) {
        std::printf("usage: test_lynxnet2 --gguf <f> --prefix <p> --in-dims N [--n-feats F] "
                    "--channels C [--layers L] [--kernel K] [--hidden H] [--glu softsign|swiglu] "
                    "--input in.bin --ref ref.bin\n");
        return 2;
    }
    std::string err;
    auto backend = ds::Backend::create("cpu", 8, &err);
    if (!backend) { std::printf("backend: %s\n", err.c_str()); return 1; }
    auto mod = ds::ModuleFile::load(gguf, backend->handle(), backend->buft(), &err);
    if (!mod) { std::printf("load: %s\n", err.c_str()); return 1; }

    FILE* f = std::fopen(input.c_str(), "rb");
    if (!f) { std::printf("cannot open %s\n", input.c_str()); return 1; }
    int32_t T = 0;
    float step = 0.0f;
    std::fread(&T, 4, 1, f);
    std::fread(&step, 4, 1, f);
    const int IN = cfg.in_dims * cfg.n_feats;
    std::vector<float> spec((size_t)IN * T), cond((size_t)cfg.hidden * T);
    std::fread(spec.data(), 4, spec.size(), f);
    std::fread(cond.data(), 4, cond.size(), f);
    std::fclose(f);

    ds::LynxNet2 net;
    if (!net.load(mod.get(), prefix, cfg, backend.get(), &err)) {
        std::printf("load net: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> out;
    if (!net.run(spec, cond, step, T, &out, &err)) {
        std::printf("run: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> refv(out.size());
    FILE* fr = std::fopen(ref.c_str(), "rb");
    if (!fr) { std::printf("cannot open %s\n", ref.c_str()); return 1; }
    std::fread(refv.data(), 4, refv.size(), fr);
    std::fclose(fr);

    double max_diff = 0.0, sum = 0.0, ref_sum = 0.0, out_sum = 0.0;
    for (size_t i = 0; i < out.size(); i++) {
        max_diff = std::max(max_diff, (double)std::fabs(out[i] - refv[i]));
        sum += (double)out[i] * out[i];
        ref_sum += (double)refv[i] * refv[i];
        out_sum += (double)out[i] * out[i];
    }
    std::printf("lynx2 [%s] T=%d IN=%d: max_abs_diff=%.6e  ref_energy=%.4f out_energy=%.4f\n",
                prefix.c_str(), T, IN, max_diff, ref_sum, out_sum);
    const bool pass = max_diff < 2e-4;
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
