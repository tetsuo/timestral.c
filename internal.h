#ifndef TS_INTERNAL_H
#define TS_INTERNAL_H

#include "timestral.h"
#include "safetensors.h"
#include <stdint.h>

enum { TS_HD = 64, TS_PS = 32, TS_Q = 21, TS_MEDIAN = 10, TS_MAX_LAYERS = 24, TS_HEAD_OUT = 672 };

typedef struct {
    int width, heads, ff, layers;
    const char *name;
} ts_architecture;

extern const ts_architecture ts_architectures[4];

typedef struct {
    const float *hidden, *output, *residual;
    const float *hidden_bias, *output_bias, *residual_bias;
} ts_resblock;

typedef struct {
    const float *norm, *qkv, *output, *gate;
} ts_attn_weights;

typedef struct {
    ts_attn_weights attention[2];
    int n_attention;
    const float *norm, *w12, *w3;
} ts_layer;

struct timestral_model {
    ts_safetensors *file;
    const ts_architecture *architecture;
    ts_resblock embedding, head;
    const float *query, *out_norm;
    ts_layer layers[TS_MAX_LAYERS];
};

typedef struct {
    int rows, variates, batch;
    float *x, *norm, *projection, *residual, *hidden;
    float *q, *k, *v, *attention, *cos, *sin, *scores, *block;
    float *loc, *scale;
    int *first, *positions;
    uint8_t *valid, *var_valid;
} ts_workspace;

/* Group rows are ordered as targets, past covariates, then known covariates.
 * Each paired encoder/decoder window contains one active forecast block. */
typedef struct {
    int time_axis;
    int encoder_patches, context_patches;
    int variates, targets, past;
} ts_attention_layout;

/* Q/K/V/out: [groups, seq, heads * dim]. key_valid: [groups, seq].
 * The query diagonal is always open, including at leading missing patches.
 * scratch holds 32 * seq floats; it is caller-owned and reused between layers. */
void ts_attention(float *out,
                  const float *q,
                  const float *k,
                  const float *v,
                  const uint8_t *key_valid,
                  int groups,
                  int seq,
                  int heads,
                  int dim,
                  int causal,
                  const ts_attention_layout *layout,
                  float *scratch);

ts_workspace *ts_workspace_new(const ts_architecture *architecture,
                               int rows,
                               int variates,
                               int max_steps,
                               int max_horizon_patches);
void ts_workspace_free(ts_workspace *w);
size_t
ts_workspace_size(const ts_architecture *architecture, int rows, int variates, int steps, int hp);

void ts_predict_block(const timestral_model *m,
                      ts_workspace *w,
                      const float *context,
                      const uint8_t *mask,
                      int stride,
                      int length,
                      int horizon_patches,
                      int targets,
                      int past);

/* Builds [rows, length/32, 64] values/missing channels. anchor_length ends the
 * context portion of the window; known rows use statistics over the full window. */
void ts_patch_features(const float *context,
                       const uint8_t *mask,
                       int rows,
                       int stride,
                       int length,
                       int anchor_length,
                       int variates,
                       int known_start,
                       float *features,
                       int *first,
                       float *loc,
                       float *scale);
float ts_context_scale(const float *context, const uint8_t *mask, int length);

void ts_clamp_nonfinite(float *quantiles);
void ts_refine(float *quantiles,
               const float *context,
               const uint8_t *mask,
               int rows,
               int stride,
               int length,
               int horizon_patches,
               const float *anchor_loc,
               const float *anchor_scale);

#endif
