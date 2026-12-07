// DiffSinger ggml engine - public C ABI (v0.1, M1 duration stage)
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS_API_VERSION 1

typedef struct ds_engine ds_engine;

typedef enum {
    DS_BACKEND_AUTO = 0,
    DS_BACKEND_CPU = 1,
    DS_BACKEND_VULKAN = 2,
} ds_backend;

typedef struct {
    ds_backend backend;
    int32_t    n_threads;   // 0 = auto
    int32_t    verbose;
} ds_options;

typedef struct {
    const int32_t* tokens;      // [n_tokens] phoneme ids (1-based; 0 = pad)
    int32_t        n_tokens;
    const int32_t* languages;   // [n_tokens] language ids (nullable)
    const int32_t* word_div;    // [n_words] phoneme count per word (sum == n_tokens)
    int32_t        n_words;
    const int32_t* word_dur;    // [n_words] frame budget per word
    const int32_t* ph_midi;     // [n_tokens] note midi per phoneme
    const float*   spk_embed;   // [384] speaker embedding (nullable -> zeros)
} ds_duration_request;

typedef struct {
    float*   ph_dur;            // [n_tokens] continuous relative durations (before integerisation)
    int32_t* ph_dur_frames;     // [n_tokens] integer frames after cumsum+round+diff
    int32_t  n_tokens;
} ds_duration_result;

int  ds_engine_create(const char* model_dir, const ds_options* opts, ds_engine** out);
void ds_engine_destroy(ds_engine* engine);
int  ds_run_duration(ds_engine* engine, const ds_duration_request* req, ds_duration_result* out);
void ds_duration_result_free(ds_duration_result* out);
const char* ds_last_error(void);
const char* ds_version(void);

#ifdef __cplusplus
}
#endif
