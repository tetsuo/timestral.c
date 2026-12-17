/* Timestral transformer/quantile head adapted to C from the Apache-2.0
 * upstream model.py and layers.py. See NOTICE. */
#include "internal.h"
#include "nn.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

void ts_workspace_free(ts_workspace *w) {
    if (!w) {
        return;
    }

    free(w->x);
    free(w->norm);
    free(w->projection);
    free(w->residual);
    free(w->hidden);
    free(w->q);
    free(w->k);
    free(w->v);
    free(w->attention);
    free(w->cos);
    free(w->sin);
    free(w->scores);
    free(w->block);
    free(w->loc);
    free(w->scale);
    free(w->first);
    free(w->positions);
    free(w->valid);
    free(w->var_valid);
    free(w);
}

/* One description drives both allocation and its requested-capacity estimate.
 * The caller's shape plan bounds every count expression before expansion. */
#define WORKSPACE_ARRAYS(X)                                       \
    X(x, tokens *width)                                           \
    X(norm, tokens *width)                                        \
    X(projection, tokens *projection_width)                       \
    X(residual, tokens *residual_width)                           \
    X(hidden, tokens * 2 * ff)                                    \
    X(q, tokens *width)                                           \
    X(k, tokens *width)                                           \
    X(v, tokens *width)                                           \
    X(attention, tokens *width)                                   \
    X(cos, tokens *TS_HD)                                         \
    X(sin, tokens *TS_HD)                                         \
    X(scores, (size_t)32 * (steps > variates ? steps : variates)) \
    X(block, (size_t)rows * hp * TS_PS * TS_Q)                    \
    X(loc, rows)                                                  \
    X(scale, rows)                                                \
    X(first, rows)                                                \
    X(positions, tokens)                                          \
    X(valid, tokens)                                              \
    X(var_valid, tokens)

size_t ts_workspace_size(const ts_architecture *a, int rows, int variates, int steps, int hp) {
    int width = a->width, ff = a->ff;
    int projection_width = 3 * width > TS_HEAD_OUT ? 3 * width : TS_HEAD_OUT;
    int residual_width = width > TS_HEAD_OUT ? width : TS_HEAD_OUT;

    if (rows < 1 || variates < 1 || steps < 1 || hp < 1 ||
        (size_t)rows > (size_t)(INT_MAX / (2 * ff)) / (size_t)steps) {
        return 0;
    }

    size_t tokens = (size_t)rows * steps, bytes = sizeof(ts_workspace);
#define COUNT(field, count)                                                          \
    do {                                                                             \
        size_t n = (size_t)(count), item_size = sizeof(*((ts_workspace *)0)->field); \
        if (n > (SIZE_MAX - bytes) / item_size)                                      \
            return 0;                                                                \
        bytes += n * item_size;                                                      \
    } while (0);
    WORKSPACE_ARRAYS(COUNT)
#undef COUNT

    return bytes;
}

ts_workspace *ts_workspace_new(const ts_architecture *a, int rows, int variates, int steps, int hp) {
    if (!ts_workspace_size(a, rows, variates, steps, hp)) {
        return NULL;
    }

    int width = a->width, ff = a->ff;
    int projection_width = 3 * width > TS_HEAD_OUT ? 3 * width : TS_HEAD_OUT;
    int residual_width = width > TS_HEAD_OUT ? width : TS_HEAD_OUT;

    ts_workspace *w = calloc(1, sizeof(*w));
    if (!w) {
        return NULL;
    }

    w->rows = rows;
    w->variates = variates;
    w->batch = rows / variates;
    size_t tokens = (size_t)rows * steps;
#define ALLOC(field, count)                        \
    do {                                           \
        size_t n_ = (size_t)(count);               \
        if (n_ > SIZE_MAX / sizeof(*w->field))     \
            goto fail;                             \
        w->field = malloc(n_ * sizeof(*w->field)); \
        if (!w->field)                             \
            goto fail;                             \
    } while (0);
    WORKSPACE_ARRAYS(ALLOC)
#undef ALLOC

    return w;

fail:
    ts_workspace_free(w);
    return NULL;
}

#undef WORKSPACE_ARRAYS

static void residual_block(float *out,
                           const float *x,
                           const ts_resblock *r,
                           int rows,
                           int in,
                           int width,
                           int hidden_width,
                           float *hidden,
                           float *skip) {
    nn_linear(hidden, x, r->hidden, r->hidden_bias, rows, in, hidden_width);
    nn_silu_inplace(hidden, rows * hidden_width);
    nn_linear(out, hidden, r->output, r->output_bias, rows, hidden_width, width);

    nn_linear(skip, x, r->residual, r->residual_bias, rows, in, width);
    nn_add_inplace(out, skip, rows * width);
}

static void attention_layer(const ts_attn_weights *a,
                            ts_workspace *w,
                            int steps,
                            int time,
                            int width,
                            int heads,
                            ts_attention_layout *layout) {
    int tokens = w->rows * steps;
    nn_rms_norm_serial(w->norm, w->x, a->norm, tokens, width, 1e-6f);
    nn_linear_nobias(w->projection, w->norm, a->qkv, tokens, width, 3 * width);

    /* Released wQKV rows are [qkv, head_dim, heads], not [qkv, heads, head_dim].
     * Split and transpose once into the kernel's head-major layout.
     * Variate attention also groups all variates at the same time position. */
    for (int r = 0; r < w->rows; r++) {
        for (int p = 0; p < steps; p++) {
            size_t src = (size_t)r * steps + p;
            size_t dst =
                time ? src : ((size_t)(r / w->variates) * steps + p) * w->variates + r % w->variates;
            for (int h = 0; h < heads; h++) {
                for (int d = 0; d < TS_HD; d++) {
                    size_t k = dst * width + h * TS_HD + d;
                    size_t j = src * 3 * width + d * heads + h;
                    w->q[k] = w->projection[j];
                    w->k[k] = w->projection[j + width];
                    w->v[k] = w->projection[j + 2 * width];
                }
            }
        }
    }

    if (time) {
        nn_apply_rope_neox(w->q, w->cos, w->sin, tokens, heads, TS_HD);
        nn_apply_rope_neox(w->k, w->cos, w->sin, tokens, heads, TS_HD);
    }
    if (layout) {
        layout->time_axis = time;
    }

    ts_attention(w->attention, w->q, w->k, w->v, time ? w->valid : w->var_valid,
                 time ? w->rows : w->batch * steps, time ? steps : w->variates, heads, TS_HD,
                 time && !layout, layout, w->scores);

    /* Q is no longer needed, and becomes the sigmoid-gate projection. */
    nn_linear_nobias(w->q, w->norm, a->gate, tokens, width, width);

    for (int r = 0; r < w->rows; r++) {
        for (int p = 0; p < steps; p++) {
            size_t dst = (size_t)r * steps + p;
            size_t src =
                time ? dst : ((size_t)(r / w->variates) * steps + p) * w->variates + r % w->variates;
            for (int d = 0; d < width; d++) {
                w->k[dst * width + d] =
                    w->attention[src * width + d] / (1 + expf(-w->q[dst * width + d]));
            }
        }
    }

    nn_linear_nobias(w->projection, w->k, a->output, tokens, width, width);
    nn_add_inplace(w->x, w->projection, tokens * width);
}

static float softplus(float x) { return x > 20 ? x : log1pf(expf(x)); }

void ts_predict_block(const timestral_model *m,
                      ts_workspace *w,
                      const float *context,
                      const uint8_t *mask,
                      int stride,
                      int length,
                      int hp,
                      int targets,
                      int past) {
    int width = m->architecture->width, ff = m->architecture->ff;
    int covariates = targets < w->variates;
    int context_patches = length / TS_PS;
    int enc = context_patches + (covariates ? hp : 0);
    int steps = covariates ? 2 * enc : enc + hp, tokens = w->rows * steps;
    ts_attention_layout layout = {0, enc, context_patches, w->variates, targets, past};

    ts_patch_features(context, mask, w->rows, stride, enc * TS_PS, length, w->variates,
                      targets + past, w->q, w->first, w->loc, w->scale);
    residual_block(w->projection, w->q, &m->embedding, w->rows * enc, 64, width, 4 * width, w->hidden,
                   w->residual);

    for (int r = 0; r < w->rows; r++) {
        memcpy(w->x + (size_t)r * steps * width, w->projection + (size_t)r * enc * width,
               (size_t)enc * width * sizeof(float));
        for (int p = enc; p < steps; p++) {
            memcpy(w->x + ((size_t)r * steps + p) * width, m->query, width * sizeof(float));
        }

        int group_start = enc;
        for (int v = 0; v < w->variates; v++) {
            int start = w->first[(r / w->variates) * w->variates + v];
            if (start < group_start) {
                group_start = start;
            }
        }
        if (group_start == enc) {
            group_start = 0;
        }

        for (int p = 0; p < steps; p++) {
            int position = covariates && p >= enc ? p - enc : p;
            w->positions[(size_t)r * steps + p] = position - group_start;
            uint8_t valid = p >= enc || p >= w->first[r];
            w->valid[(size_t)r * steps + p] = valid;
            size_t vi = ((size_t)(r / w->variates) * steps + p) * w->variates + r % w->variates;
            w->var_valid[vi] = valid;
        }
    }

    nn_compute_rope_neox(w->cos, w->sin, w->positions, tokens, TS_HD, 32, 10000);

    for (int l = 0; l < m->architecture->layers; l++) {
        const ts_layer *layer = &m->layers[l];
        for (int a = 0; a < layer->n_attention; a++) {
            attention_layer(&layer->attention[a], w, steps, a == 0, width, m->architecture->heads,
                            covariates ? &layout : NULL);
        }

        nn_rms_norm_serial(w->norm, w->x, layer->norm, tokens, width, 1e-6f);
        nn_linear_nobias(w->hidden, w->norm, layer->w12, tokens, width, 2 * ff);
        for (int t = 0; t < tokens; t++) {
            float *gate = w->hidden + (size_t)t * 2 * ff;
            float *up = gate + ff;
            /* SiLU applies to the second w12 half (the first argument). */
            nn_silu_mul_inplace(up, gate, ff);
            /* The released FFN widths fit within the QKV projection buffer. */
            memcpy(w->projection + (size_t)t * ff, up, ff * sizeof(float));
        }

        nn_linear_nobias(w->residual, w->projection, layer->w3, tokens, ff, width);
        nn_add_inplace(w->x, w->residual, tokens * width);
    }

    nn_rms_norm_serial(w->norm, w->x, m->out_norm, tokens, width, 1e-6f);
    for (int r = 0; r < w->rows; r++) {
        memcpy(w->q + (size_t)r * hp * width,
               w->norm + ((size_t)r * steps + enc + (covariates ? context_patches : 0)) * width,
               (size_t)hp * width * sizeof(float));
    }

    residual_block(w->projection, w->q, &m->head, w->rows * hp, width, TS_HEAD_OUT, 4 * width,
                   w->hidden, w->residual);

    const double *levels = timestral_quantile_levels();
    for (int r = 0; r < w->rows; r++) {
        for (int t = 0; t < hp * TS_PS; t++) {
            const float *raw = w->projection + ((size_t)r * hp * TS_PS + t) * TS_Q;
            float *q = w->block + ((size_t)r * hp * TS_PS + t) * TS_Q;
            q[TS_MEDIAN] = raw[TS_MEDIAN];

            float sum = 0;
            for (int k = TS_MEDIAN - 1; k >= 0; k--) {
                sum += (3 * (float)(levels[k + 1] - levels[k])) * softplus(raw[k]);
                q[k] = raw[TS_MEDIAN] - sum;
            }

            sum = 0;
            for (int k = TS_MEDIAN + 1; k < TS_Q; k++) {
                sum += (3 * (float)(levels[k] - levels[k - 1])) * softplus(raw[k]);
                q[k] = raw[TS_MEDIAN] + sum;
            }

            for (int k = 0; k < TS_Q; k++) {
                if (q[k] > FLT_MAX) {
                    q[k] = FLT_MAX;
                }
                if (q[k] < -FLT_MAX) {
                    q[k] = -FLT_MAX;
                }
                q[k] = sinhf(q[k]) * w->scale[r] + w->loc[r];
            }
            ts_clamp_nonfinite(q);
        }
    }

    for (int b = 0; b < w->batch; b++) {
        size_t row = (size_t)b * w->variates;
        ts_refine(w->block + row * hp * TS_PS * TS_Q, context + row * stride, mask + row * stride,
                  targets, stride, length, hp, w->loc + row, w->scale + row);
    }
}
