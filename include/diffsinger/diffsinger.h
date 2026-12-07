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

typedef struct {
    const int32_t* tokens;       // [n_tokens]
    int32_t        n_tokens;
    const int32_t* languages;    // [n_tokens] (nullable)
    const int32_t* durations;    // [n_tokens] frames per phoneme
    const float*   f0;           // [n_frames] Hz
    const float*   breathiness;  // [n_frames]
    const float*   voicing;      // [n_frames]
    const float*   tension;      // [n_frames]
    const float*   gender;       // [n_frames] -1..1
    const float*   velocity;     // [n_frames] time stretch factor
    const float*   spk_embed;    // [n_frames * 384] row-major per frame (nullable -> zeros)
    int32_t        n_frames;
    float          depth;        // reflow depth (0 = config default)
    int32_t        steps;        // 0 = config default
    const float*   noise;        // [n_frames * n_mel_bins] row-major (nullable -> seeded)
    uint32_t       seed;         // used when noise == NULL
} ds_acoustic_request;

typedef struct {
    float*  mel;                 // [n_frames * n_mel_bins] row-major
    int32_t n_frames;
    int32_t n_mel_bins;
} ds_acoustic_result;

int  ds_engine_create(const char* model_dir, const ds_options* opts, ds_engine** out);
void ds_engine_destroy(ds_engine* engine);
int  ds_run_duration(ds_engine* engine, const ds_duration_request* req, ds_duration_result* out);
int  ds_run_acoustic(ds_engine* engine, const ds_acoustic_request* req, ds_acoustic_result* out);
void ds_acoustic_result_free(ds_acoustic_result* out);

typedef struct {
    const int32_t* tokens;      // [n_tokens]
    int32_t        n_tokens;
    const int32_t* languages;   // [n_tokens] (nullable)
    const int32_t* ph_dur;      // [n_tokens] frames per phoneme
    const float*   note_midi;   // [n_notes] MIDI, negative = padding
    int32_t        n_notes;
    const int32_t* note_rest;   // [n_notes] 0/1
    const int32_t* note_dur;    // [n_notes] frames per note
    const float*   pitch;       // [n_frames] previous take (MIDI)
    const float*   expr;        // [n_frames] 0..1 (nullable -> 1)
    const int32_t* retake;      // [n_frames] 0/1, 1 = regenerate
    const float*   spk;         // [384] speaker embedding (nullable -> zeros)
    int32_t        n_frames;
    const float*   noise;       // [repeat_bins * n_frames] channel-major (nullable -> seeded)
    uint32_t       seed;
} ds_pitch_request;

typedef struct {
    float*  pitch_pred;   // [n_frames] absolute MIDI
    float*  base_pitch;   // [n_frames] note-derived smoothed curve (nullable output)
    int32_t n_frames;
} ds_pitch_result;

typedef struct {
    const int32_t* tokens;      // [n_tokens]
    int32_t        n_tokens;
    const int32_t* languages;   // [n_tokens] (nullable)
    const int32_t* ph_dur;      // [n_tokens]
    const float*   pitch;       // [n_frames] MIDI
    const float*   values;      // [n_features * n_frames] channel-major (nullable -> zeros)
    const int32_t* retake;      // [n_features * n_frames] 0/1, 1 = regenerate
    int32_t        n_features;  // must match the model (3 for MODEL1116)
    const float*   spk;         // [384] (nullable -> zeros)
    int32_t        n_frames;
    const float*   noise;       // [n_features*repeat_bins*n_frames] (nullable -> seeded)
    uint32_t       seed;
} ds_variance_request;

typedef struct {
    float*  values;      // [n_features * n_frames] channel-major
    int32_t n_features;
    int32_t n_frames;
} ds_variance_result;

int  ds_run_pitch(ds_engine* engine, const ds_pitch_request* req, ds_pitch_result* out);
void ds_pitch_result_free(ds_pitch_result* out);
int  ds_run_variance(ds_engine* engine, const ds_variance_request* req, ds_variance_result* out);
void ds_variance_result_free(ds_variance_result* out);

typedef struct {
    const int32_t* tokens;      // [n_tokens]
    int32_t        n_tokens;
    const int32_t* languages;   // [n_tokens] (nullable)
    const int32_t* word_div;    // [n_words]
    int32_t        n_words;
    const int32_t* word_dur;    // [n_words] frame budget (sum == n_frames)
    const int32_t* ph_midi;     // [n_tokens]
    const float*   f0;          // [n_frames] Hz (caller curve)
    const float*   gender;      // [n_frames] -1..1 (nullable -> 0)
    const float*   velocity;    // [n_frames] (nullable -> 1)
    const float*   spk;         // [384] (nullable -> zeros)
    int32_t        n_frames;    // expected total frames (sum of word_dur)
    float          depth;       // acoustic reflow depth (0 -> config)
    int32_t        steps;       // acoustic steps (0 -> config)
    int32_t        cache_dit_fn;// 0/1 -> off; >1 enables cache-dit with this fn
    uint32_t       seed;
} ds_render_request;

typedef struct {
    float*  mel;          // [n_frames * n_mel_bins] row-major
    int32_t n_frames;
    int32_t n_mel_bins;
} ds_render_result;

int  ds_run_render(ds_engine* engine, const ds_render_request* req, ds_render_result* out);
void ds_render_result_free(ds_render_result* out);

typedef struct {
    const float* mel;        // [n_frames * n_mel_bins] row-major
    const float* f0;         // [n_frames] Hz (required, 0 = unvoiced)
    int32_t      n_frames;
    int32_t      n_mel_bins; // must match the loaded vocoder (128)
} ds_vocoder_request;

typedef struct {
    float*  wav;             // [n_samples] mono, sampling_rate = vocoder config (44100)
    int32_t n_samples;
} ds_vocoder_result;

int  ds_run_vocoder(ds_engine* engine, const ds_vocoder_request* req, ds_vocoder_result* out);
void ds_vocoder_result_free(ds_vocoder_result* out);

void ds_duration_result_free(ds_duration_result* out);
const char* ds_last_error(void);
const char* ds_version(void);

#ifdef __cplusplus
}
#endif

