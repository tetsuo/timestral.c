/* CPU forecasting API. C adaptation of the Apache-2.0 Timestral forecaster,
 * including independent mirrored rollouts and advancing-frame refinement.
 * See NOTICE for the pinned reference implementation and license. */
#include "internal.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

size_t timestral_output_size(size_t batch, size_t variates, size_t horizon) {
    if (!batch || !variates || !horizon || batch > SIZE_MAX / variates) {
        return 0;
    }

    size_t rows = batch * variates;
    if (horizon > SIZE_MAX / rows) {
        return 0;
    }

    size_t n = rows * horizon;
    if (n > SIZE_MAX / (TS_Q * sizeof(float))) {
        return 0;
    }
    return n * TS_Q;
}

static int fail(char *err, size_t n, const char *message) {
    if (err && n) {
        snprintf(err, n, "%s", message);
    }
    return -1;
}

typedef struct {
    timestral_options options;
    size_t count, context_elements;
    int rows, variates, maxsteps, maxhp, stride;
} forecast_plan;

static int plan_forecast(const ts_architecture *architecture,
                         size_t batch,
                         size_t variates,
                         size_t length,
                         size_t horizon,
                         size_t past_count,
                         size_t known_count,
                         const timestral_options *options,
                         forecast_plan *p,
                         char *err,
                         size_t errlen) {
    p->options = options ? *options : timestral_default_options();

    const timestral_options *o = &p->options;

    p->count = timestral_output_size(batch, variates, horizon);

    if (!length || !p->count || horizon > (size_t)INT_MAX - TS_PS || batch > INT_MAX ||
        variates > INT_MAX || past_count > (size_t)INT_MAX - variates ||
        known_count > (size_t)INT_MAX - variates - past_count || length > SIZE_MAX - horizon) {
        return fail(err, errlen, "invalid tensor dimensions");
    }

    size_t all_variates = variates + past_count + known_count;

    if (batch > INT_MAX / all_variates ||
        length + horizon > SIZE_MAX / sizeof(float) / (batch * all_variates)) {
        return fail(err, errlen, "invalid tensor dimensions");
    }

    if (o->max_context < 1 || o->max_context > TIMESTRAL_MAX_CONTEXT || o->block_patches < 1 ||
        o->block_patches > 32 || (o->symmetric_averaging != 0 && o->symmetric_averaging != 1) ||
        (o->clip_nonnegative != 0 && o->clip_nonnegative != 1) || !isfinite(o->quantile_cap) ||
        o->quantile_cap < 0 || !isfinite(o->extreme_value_threshold) ||
        o->extreme_value_threshold < 0) {
        return fail(err, errlen, "invalid forecast options");
    }

    p->variates = (int)all_variates;
    p->rows = (int)(batch * all_variates);

    int keep = length > (size_t)o->max_context ? o->max_context : (int)length;
    int initial = (keep + TS_PS - 1) / TS_PS * TS_PS;
    int maxctx = (o->max_context + TS_PS - 1) / TS_PS * TS_PS;

    p->maxhp = (int)((horizon + TS_PS - 1) / TS_PS);
    if (p->maxhp > o->block_patches) {
        p->maxhp = o->block_patches;
    }

    size_t grown = (size_t)initial + (horizon - 1) / ((size_t)p->maxhp * TS_PS) * p->maxhp * TS_PS;

    int maxenc = grown > (size_t)maxctx ? maxctx : (int)grown;

    p->maxsteps = maxenc / TS_PS + p->maxhp;

    if (past_count || known_count) {
        p->maxsteps *= 2;
    }

    if ((size_t)p->rows > (size_t)(INT_MAX / (2 * architecture->ff)) / (size_t)p->maxsteps) {
        return fail(err, errlen, "request exceeds CPU workspace dimensions");
    }

    p->stride = maxenc + p->maxhp * TS_PS;

    if ((size_t)p->rows > SIZE_MAX / sizeof(float) / (size_t)p->stride) {
        return fail(err, errlen, "workspace size overflow");
    }

    p->context_elements = (size_t)p->rows * p->stride;

    return 0;
}

static size_t workspace_size(const ts_architecture *architecture,
                             size_t batch,
                             size_t variates,
                             size_t length,
                             size_t horizon,
                             size_t past_count,
                             size_t known_count,
                             const timestral_options *options) {
    forecast_plan p;

    if (plan_forecast(architecture, batch, variates, length, horizon, past_count, known_count,
                      options, &p, NULL, 0)) {
        return 0;
    }

    size_t bytes = ts_workspace_size(architecture, p.rows, p.variates, p.maxsteps, p.maxhp);

    if (!bytes) {
        return 0;
    }

    const size_t extra[] = {p.context_elements * sizeof(float), p.context_elements,
                            (size_t)p.rows * 2 * sizeof(float),
                            p.options.symmetric_averaging ? p.count * sizeof(float) : 0};

    for (size_t i = 0; i < sizeof(extra) / sizeof(*extra); i++) {
        if (extra[i] > SIZE_MAX - bytes) {
            return 0;
        }
        bytes += extra[i];
    }

    return bytes;
}

size_t timestral_workspace_size(
    size_t batch, size_t variates, size_t length, size_t horizon, const timestral_options *options) {
    return workspace_size(&ts_architectures[0], batch, variates, length, horizon, 0, 0, options);
}

size_t timestral_model_workspace_size(const timestral_model *model,
                                      size_t batch,
                                      size_t variates,
                                      size_t length,
                                      size_t horizon,
                                      const timestral_options *options) {
    return timestral_model_covariate_workspace_size(model, batch, variates, length, horizon, 0, 0,
                                                    options);
}

size_t timestral_model_covariate_workspace_size(const timestral_model *model,
                                                size_t batch,
                                                size_t variates,
                                                size_t length,
                                                size_t horizon,
                                                size_t past_count,
                                                size_t known_count,
                                                const timestral_options *options) {
    return model ? workspace_size(model->architecture, batch, variates, length, horizon, past_count,
                                  known_count, options)
                 : 0;
}

static int run_pass(const timestral_model *m,
                    ts_workspace *w,
                    const float *input,
                    const uint8_t *observed,
                    int targets,
                    const timestral_covariates *covariates,
                    size_t input_length,
                    int horizon,
                    const timestral_options *opts,
                    int negate,
                    float *out,
                    float *context,
                    uint8_t *mask,
                    int stride,
                    float *bounds) {
    int keep = input_length > (size_t)opts->max_context ? opts->max_context : (int)input_length;
    int initial = (keep + TS_PS - 1) / TS_PS * TS_PS;
    int pad = initial - keep;
    int past = (int)covariates->past_count;

    for (int r = 0; r < w->rows; r++) {
        float *x = context + (size_t)r * stride;
        uint8_t *obs = mask + (size_t)r * stride;
        memset(x, 0, (size_t)pad * sizeof(float));
        memset(obs, 0, (size_t)pad);

        float lo = INFINITY, hi = -INFINITY;
        int group = r / w->variates, variable = r % w->variates;
        const float *source;
        const uint8_t *source_mask = NULL;

        if (variable < targets) {
            size_t start = ((size_t)group * targets + variable) * input_length;
            source = input + start;
            if (observed) {
                source_mask = observed + start;
            }
        } else if (variable < targets + past) {
            source = covariates->past + ((size_t)group * past + variable - targets) * input_length;
        } else {
            source = covariates->known +
                     ((size_t)group * covariates->known_count + variable - targets - past) *
                         (input_length + horizon);
        }

        for (int t = 0; t < keep; t++) {
            size_t i = input_length - keep + t;
            int valid = isfinite(source[i]) && (!source_mask || source_mask[i]);
            float value = valid ? (negate ? -source[i] : source[i]) : 0;
            x[pad + t] = value;
            obs[pad + t] = (uint8_t)valid;
            if (valid) {
                lo = fminf(lo, value);
                hi = fmaxf(hi, value);
            }
        }

        if (lo == INFINITY) {
            lo = hi = 0;
        }

        float cap = ts_context_scale(x, obs, initial) * opts->quantile_cap;

        bounds[2 * r] = lo - cap;
        bounds[2 * r + 1] = hi + cap;
    }

    int length = initial, offset = 0;

    while (offset < horizon) {
        int hp = (horizon - offset + TS_PS - 1) / TS_PS;
        if (hp > opts->block_patches) {
            hp = opts->block_patches;
        }
        int block_length = hp * TS_PS;

        if (targets < w->variates) {
            for (int r = 0; r < w->rows; r++) {
                float *future = context + (size_t)r * stride + length;
                uint8_t *future_mask = mask + (size_t)r * stride + length;
                int variable = r % w->variates;
                const float *source = variable >= targets + past
                                          ? covariates->known +
                                                ((size_t)(r / w->variates) * covariates->known_count +
                                                 variable - targets - past) *
                                                    (input_length + horizon) +
                                                input_length + offset
                                          : NULL;

                for (int t = 0; t < block_length; t++) {
                    int valid = source && t < horizon - offset && isfinite(source[t]);
                    future[t] = valid ? (negate ? -source[t] : source[t]) : 0;
                    future_mask[t] = (uint8_t)valid;
                }
            }
        }

        ts_predict_block(m, w, context, mask, stride, length, hp, targets, past);

        int take = horizon - offset < block_length ? horizon - offset : block_length;
        for (int r = 0; r < w->rows; r++) {
            int variable = r % w->variates;
            if (variable >= targets) {
                continue;
            }

            size_t output_row = (size_t)(r / w->variates) * targets + variable;
            const float *src = w->block + (size_t)r * block_length * TS_Q;
            float *dst = out + (output_row * horizon + offset) * TS_Q;

            for (int t = 0; t < take; t++) {
                for (int k = 0; k < TS_Q; k++) {
                    float value = src[(size_t)t * TS_Q + k];
                    if (isnan(value)) {
                        return -1;
                    }
                    if (opts->quantile_cap > 0) {
                        value = fminf(fmaxf(value, bounds[2 * r]), bounds[2 * r + 1]);
                    }
                    dst[(size_t)t * TS_Q + k] = value;
                }
            }
        }

        offset += take;
        if (offset == horizon) {
            break;
        }

        for (int r = 0; r < w->rows; r++) {
            float *x = context + (size_t)r * stride;
            uint8_t *obs = mask + (size_t)r * stride;
            for (int t = 0; t < block_length && r % w->variates < targets; t++) {
                /* Feedback is uncapped and unmirrored; the outer clampsym
                 * operation must not alter either autoregressive trajectory. */
                float median = w->block[((size_t)r * block_length + t) * TS_Q + TS_MEDIAN];
                x[length + t] =
                    isfinite(median) && fabsf(median) < opts->extreme_value_threshold ? median : 0;
                obs[length + t] = 1;
            }

            int new_length = length + block_length;
            if (new_length > opts->max_context) {
                int retained = opts->max_context / TS_PS * TS_PS;
                if (retained < TS_PS) {
                    retained = TS_PS;
                }
                memmove(x, x + new_length - retained, (size_t)retained * sizeof(float));
                memmove(obs, obs + new_length - retained, (size_t)retained);
            }
        }

        length += block_length;
        if (length > opts->max_context) {
            length = opts->max_context / TS_PS * TS_PS;
            if (length < TS_PS) {
                length = TS_PS;
            }
        }
    }
    return 0;
}

int timestral_forecast(const timestral_model *m,
                       const float *input,
                       const uint8_t *observed,
                       size_t batch,
                       size_t variates,
                       size_t length,
                       size_t horizon,
                       const timestral_options *options,
                       float *out,
                       char *err,
                       size_t errlen) {
    return timestral_forecast_covariates(m, input, observed, batch, variates, length, horizon, NULL,
                                         options, out, err, errlen);
}

int timestral_forecast_covariates(const timestral_model *m,
                                  const float *input,
                                  const uint8_t *observed,
                                  size_t batch,
                                  size_t variates,
                                  size_t length,
                                  size_t horizon,
                                  const timestral_covariates *covariates,
                                  const timestral_options *options,
                                  float *out,
                                  char *err,
                                  size_t errlen) {
    if (err && errlen) {
        err[0] = 0;
    }
    if (!m || !input || !out) {
        return fail(err, errlen, "NULL forecast argument");
    }

    timestral_covariates cov = covariates ? *covariates : (timestral_covariates){0};

    if ((cov.past_count && !cov.past) || (cov.known_count && !cov.known)) {
        return fail(err, errlen, "NULL covariate input");
    }

    forecast_plan p;

    if (plan_forecast(m->architecture, batch, variates, length, horizon, cov.past_count,
                      cov.known_count, options, &p, err, errlen)) {
        return TIMESTRAL_ERROR;
    }

    timestral_options opts = p.options;
    size_t count = p.count, context_elements = p.context_elements;
    int rows = p.rows, stride = p.stride;
    ts_workspace *w = ts_workspace_new(m->architecture, rows, p.variates, p.maxsteps, p.maxhp);
    float *context = malloc(context_elements * sizeof(float));
    uint8_t *mask = malloc(context_elements);
    float *bounds = malloc((size_t)rows * 2 * sizeof(float));
    float *mirrored = opts.symmetric_averaging ? malloc(count * sizeof(float)) : NULL;
    int result = -1;

    if (!w || !context || !mask || !bounds || (opts.symmetric_averaging && !mirrored)) {
        fail(err, errlen, "out of memory allocating forecast workspace");
        result = TIMESTRAL_NOMEM;
        goto done;
    }

    if (run_pass(m, w, input, observed, (int)variates, &cov, length, (int)horizon, &opts, 0, out,
                 context, mask, stride, bounds)) {
        fail(err, errlen, "forecast produced NaN; input is numerically degenerate");
        goto done;
    }

    if (opts.symmetric_averaging) {
        if (run_pass(m, w, input, observed, (int)variates, &cov, length, (int)horizon, &opts, 1,
                     mirrored, context, mask, stride, bounds)) {
            fail(err, errlen, "mirrored forecast produced NaN");
            goto done;
        }
        for (size_t t = 0; t < count / TS_Q; t++) {
            for (int k = 0; k < TS_Q; k++) {
                out[t * TS_Q + k] = .5f * (out[t * TS_Q + k] - mirrored[t * TS_Q + TS_Q - 1 - k]);
            }
        }
    }

    for (size_t r = 0; r < batch * variates; r++) {
        int any = 0, nonnegative = 1;
        if (opts.clip_nonnegative) {
            for (size_t t = 0; t < length; t++) {
                size_t i = (size_t)r * length + t;
                if (isfinite(input[i]) && (!observed || observed[i])) {
                    any = 1;
                    if (input[i] < 0) {
                        nonnegative = 0;
                    }
                }
            }
        }

        for (size_t t = 0; t < horizon * TS_Q; t++) {
            float *q = out + (size_t)r * horizon * TS_Q + t;
            if (opts.clip_nonnegative && any && nonnegative && *q < 0) {
                *q = 0;
            }
            if (!isfinite(*q)) {
                fail(err, errlen, "forecast is not finite");
                goto done;
            }
        }
    }

    result = 0;

done:
    ts_workspace_free(w);
    free(context);
    free(mask);
    free(bounds);
    free(mirrored);
    return result;
}
