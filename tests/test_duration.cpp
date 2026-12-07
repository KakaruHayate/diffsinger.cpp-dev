// Minimal M1 test: engine creation smoke test when DS_MODEL_DIR is set.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "diffsinger/diffsinger.h"

int main() {
    const char* dir = std::getenv("DS_MODEL_DIR");
    if (!dir) {
        std::printf("[test_duration] DS_MODEL_DIR not set - skip\n");
        return 0;
    }
    ds_options opts = {};
    opts.backend = DS_BACKEND_CPU;
    opts.n_threads = 4;
    ds_engine* eng = nullptr;
    if (ds_engine_create(dir, &opts, &eng) != 0) {
        std::printf("[test_duration] create failed: %s\n", ds_last_error());
        return 1;
    }
    ds_engine_destroy(eng);
    std::printf("[test_duration] ok\n");
    return 0;
}
