/* Timestral CPU inference. Numerical tensors are contiguous FP32; category codes are FP64. */
#ifndef TIMESTRAL_H
#define TIMESTRAL_H

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__)
#    define TIMESTRAL_API __attribute__((visibility("default")))
#else
#    define TIMESTRAL_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TIMESTRAL_QUANTILES   21
#define TIMESTRAL_MAX_CONTEXT 32768

typedef struct timestral_model timestral_model;

/* All option fields are required; initialize with timestral_default_options(). */
typedef struct {
    int max_context;         /* 1..32768; keep the latest observations */
    int block_patches;       /* 1..32; each patch is 32 steps */
    int symmetric_averaging; /* 0 or 1 */
    int clip_nonnegative;    /* 0 or 1 */
    float quantile_cap;      /* >=0; 0 disables context-range clipping */
    float
        extreme_value_threshold; /* finite >=0; feedback medians at or above this magnitude become 0 */
} timestral_options;

/* Optional numerical inputs, contiguous and aligned with the target histories.
 * past: [batch, past_count, length].
 * known: [batch, known_count, length + horizon], history followed by future.
 * Non-finite values are missing. A zero count requires no buffer. */
typedef struct {
    size_t past_count, known_count;
    const float *past, *known;
} timestral_covariates;

TIMESTRAL_API timestral_options timestral_default_options(void);

/* Loads config.json and model.safetensors from a directory.
 * Released 5M, 28M, 123M and 209M architectures with F32 weights are supported. */
TIMESTRAL_API timestral_model *timestral_load(const char *directory, char *error, size_t error_size);
TIMESTRAL_API void timestral_free(timestral_model *model);

/* Immutable model label, or NULL for a NULL model. */
TIMESTRAL_API const char *timestral_model_name(const timestral_model *model);

/* Immutable process-lifetime table. Probabilities increase from .01 to .99. */
TIMESTRAL_API const double *timestral_quantile_levels(void);

/* Number of output floats, or 0 on invalid dimensions/overflow. */
TIMESTRAL_API size_t timestral_output_size(size_t batch, size_t variates, size_t horizon);

/* Peak requested C heap scratch (bytes), excluding caller buffers, weights,
 * stack, allocator overhead and BLAS/library-owned storage. No allocation/inference.
 * Uses the 5M architecture. Zero = invalid. */
TIMESTRAL_API size_t timestral_workspace_size(
    size_t batch, size_t variates, size_t length, size_t horizon, const timestral_options *options);

/* Uses the loaded architecture and the same buffer list as forecast.
 * Zero means a NULL model, invalid dimensions/options or size overflow. */
TIMESTRAL_API size_t timestral_model_workspace_size(const timestral_model *model,
                                                    size_t batch,
                                                    size_t variates,
                                                    size_t length,
                                                    size_t horizon,
                                                    const timestral_options *options);
TIMESTRAL_API size_t timestral_model_covariate_workspace_size(const timestral_model *model,
                                                              size_t batch,
                                                              size_t variates,
                                                              size_t length,
                                                              size_t horizon,
                                                              size_t past_count,
                                                              size_t known_count,
                                                              const timestral_options *options);

/* Reusable per-channel categorical scratch, or zero on invalid length/overflow. */
TIMESTRAL_API size_t timestral_categorical_workspace_size(size_t length);

/* Encode one category row, codes/out: [length + horizon]. Codes are finite FP64
 * or NaN. target/mask: [length], with the same missing-value rules as forecast.
 * A single target uses smoothed category means over its retained forward-filled
 * history. NaN is a category; unseen future codes use the overall mean.
 * NULL target passes raw codes to FP32 for multivariate groups; finite overflow
 * saturates to FP32 limits. No workspace is needed in that mode.
 * Otherwise workspace must be malloc-aligned and meet the size query.
 * Buffers must not overlap. No allocation or inference. Returns 0 or ERROR. */
TIMESTRAL_API int timestral_encode_categorical(const float *target,
                                               const uint8_t *mask,
                                               size_t length,
                                               size_t max_context,
                                               const double *codes,
                                               size_t horizon,
                                               float *out,
                                               void *workspace,
                                               size_t workspace_size);

#define TIMESTRAL_ERROR (-1)
#define TIMESTRAL_NOMEM (-2)

/* context/mask: [batch, variates, length], oldest first.
 * Non-finite values and zero mask bytes are missing. mask may be NULL.
 * out: [batch, variates, horizon, 21], allocated by the caller (see output_size).
 * options may be NULL for defaults. Returns 0 on success, TIMESTRAL_ERROR for
 * invalid/numerically degenerate input, TIMESTRAL_NOMEM for scratch refusal.
 * Input/output buffers must not overlap. out may be partially written on error.
 * Calls own their scratch; one immutable model can be used concurrently.
 * Do not free the model or modify its checkpoint files during a call. */
TIMESTRAL_API int timestral_forecast(const timestral_model *model,
                                     const float *context,
                                     const uint8_t *mask,
                                     size_t batch,
                                     size_t variates,
                                     size_t length,
                                     size_t horizon,
                                     const timestral_options *options,
                                     float *out,
                                     char *error,
                                     size_t error_size);

/* The output contains targets only. Covariates are borrowed until return.
 * NULL covariates is equivalent to timestral_forecast. Other contracts match it. */
TIMESTRAL_API int timestral_forecast_covariates(const timestral_model *model,
                                                const float *context,
                                                const uint8_t *mask,
                                                size_t batch,
                                                size_t variates,
                                                size_t length,
                                                size_t horizon,
                                                const timestral_covariates *covariates,
                                                const timestral_options *options,
                                                float *out,
                                                char *error,
                                                size_t error_size);

#ifdef __cplusplus
}
#endif
#endif
