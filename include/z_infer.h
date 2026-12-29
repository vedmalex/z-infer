#ifndef Z_INFER_H
#define Z_INFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Z_INFER_ABI_VERSION 1

typedef struct ZInferStt ZInferStt;

/* Returns Z_INFER_ABI_VERSION (1). */
uint32_t z_infer_abi_version(void);

/*
 * Opens an STT model from a local file path (GGUF: GigaAM v4, Qwen3-ASR,
 * Cohere Transcribe 2.0; or GGML: Whisper .bin).
 * Architecture is auto-detected from file magic and metadata.
 * n_threads == 0 selects an automatic thread count.
 * On failure, returns NULL and optionally writes an error string to *err_out
 * (must be freed with z_infer_string_free).
 */
ZInferStt* z_infer_stt_open(const char* model_path, uint32_t n_threads, char** err_out);

/*
 * Returns the static architecture name for an open handle:
 * "gigaam", "qwen3_asr", "cohere_v2", or "whisper" (or "unknown" if NULL).
 * Do NOT free the returned pointer.
 */
const char* z_infer_stt_model_arch(const ZInferStt* handle);

/*
 * Thread-safely transcribes 16 kHz mono float32 PCM samples.
 * lang may be NULL or "" (defaults to "ru" for Whisper, optional for Cohere).
 * Returns 0 on success and writes a UTF-8 null-terminated string to *text_out
 * (must be freed with z_infer_string_free).
 * Returns non-zero on error and optionally writes a message to *err_out.
 */
int32_t z_infer_stt_transcribe_f32(
    ZInferStt* handle,
    const float* pcm_16k,
    size_t n_samples,
    const char* lang,
    char** text_out,
    char** err_out
);

/* Closes the handle and frees all model resources. Safe to call with NULL. */
void z_infer_stt_close(ZInferStt* handle);

/* Frees a string allocated by z_infer_* (text_out or err_out). Safe with NULL. */
void z_infer_string_free(char* s);

#ifdef __cplusplus
}
#endif

#endif /* Z_INFER_H */
