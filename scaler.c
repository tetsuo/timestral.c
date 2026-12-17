/* C adaptation of Timestral scaler.py and the advancing-frame refinement in
 * forecaster.py, revision a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff.
 * Upstream inference code is Apache-2.0; see NOTICE and licenses/. */
#include "internal.h"
#include <float.h>
#include <math.h>
#include <stddef.h>

typedef struct {
    double count, sum, mean, m2;
} moments;

static void observe(moments *s, float value) {
    double old = s->mean;
    s->count += 1;
    s->sum += (double)value;
    s->mean = s->sum / s->count;
    s->m2 += ((double)value - old) * ((double)value - s->mean);
}

static float stddev(const moments *s) {
    double variance = s->m2 / fmax(s->count - 1, 1);
    return (float)fmax(sqrt(fmax(variance, 0)), 1e-6);
}

float ts_context_scale(const float *x, const uint8_t *mask, int length) {
    moments s = {0};

    for (int i = 0; i < length; i++) {
        if (mask[i]) {
            observe(&s, x[i]);
        }
    }
    return stddev(&s);
}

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
                       float *scale) {
    int patches = length / TS_PS;

    for (int r = 0; r < rows; r++) {
        const float *x = context + (size_t)r * stride;
        const uint8_t *obs = mask + (size_t)r * stride;
        moments s = {0};
        int known = r % variates >= known_start;
        float known_loc = 0, known_scale = 1;
        int binary = 0;

        if (known) {
            double sum = 0, squares = 0;
            int count = 0, zero_one = 1;
            for (int t = 0; t < length; t++) {
                if (obs[t]) {
                    sum += x[t];
                    count++;
                    zero_one &= x[t] == 0 || x[t] == 1;
                }
            }

            known_loc = (float)sum / (float)(count ? count : 1);

            for (int t = 0; t < length; t++) {
                if (obs[t]) {
                    float delta = x[t] - known_loc;
                    squares += delta * delta;
                }
            }

            known_scale = fmaxf(sqrtf((float)squares / (float)(count ? count : 1)), 1e-6f);
            binary = count && zero_one;

            if (binary) {
                known_loc = 0;
                known_scale = 1;
            }
        }

        first[r] = patches;

        for (int p = 0; p < patches; p++) {
            for (int j = 0; j < TS_PS; j++) {
                int t = p * TS_PS + j;
                if (obs[t]) {
                    observe(&s, x[t]);
                    if (p < first[r]) {
                        first[r] = p;
                    }
                }
            }

            float mean = known ? known_loc : (float)s.mean;
            float sd = known ? known_scale : stddev(&s);
            float *f = features + ((size_t)r * patches + p) * 2 * TS_PS;

            for (int j = 0; j < TS_PS; j++) {
                int t = p * TS_PS + j;
                float value = obs[t] ? (x[t] - mean) / sd : 0;
                f[j] = obs[t] && !binary ? asinhf(value) : value;
                f[TS_PS + j] = obs[t] ? 0 : 1;
            }

            if ((p + 1) * TS_PS == anchor_length) {
                loc[r] = mean;
                scale[r] = sd;
            }
        }
    }
}

void ts_clamp_nonfinite(float *q) {
    float lo = INFINITY, hi = -INFINITY;

    for (int i = 0; i < TS_Q; i++) {
        if (isfinite(q[i])) {
            lo = fminf(lo, q[i]);
            hi = fmaxf(hi, q[i]);
        }
    }

    if (hi == -INFINITY) {
        lo = hi = 0;
    }

    for (int i = 0; i < TS_Q; i++) {
        if (q[i] == INFINITY) {
            q[i] = hi;
        } else if (q[i] == -INFINITY) {
            q[i] = lo;
        }
    }
}

void ts_refine(float *quantiles,
               const float *context,
               const uint8_t *mask,
               int rows,
               int stride,
               int length,
               int patches,
               const float *anchor_loc,
               const float *anchor_scale) {
    if (patches <= 1) {
        return;
    }

    const double clip = sqrt((double)FLT_MAX) / 1e3;

    for (int r = 0; r < rows; r++) {
        const float *x = context + (size_t)r * stride;
        const uint8_t *obs = mask + (size_t)r * stride;
        float *q = quantiles + (size_t)r * patches * TS_PS * TS_Q;

        /* Context moments are accumulated in float64, as in the upstream
         * patch-wise Welford scan. Missing entries have zero statistical weight. */
        double count = 0, sum = 0, m2 = 0;

        for (int t = 0; t < length; t++) {
            if (obs[t]) {
                count++;
                sum += x[t];
            }
        }

        double mean = sum / fmax(count, 1);

        for (int t = 0; t < length; t++) {
            if (obs[t]) {
                double delta = (double)x[t] - mean;
                m2 += delta * delta;
            }
        }

        double offset = mean;
        float loc[32], scale[32];

        for (int p = 0; p < patches; p++) {
            double sd = fmax(sqrt(fmax(m2 / fmax(count - 1, 1), 0)), 1e-6);

            loc[p] = p == 0 ? anchor_loc[r] : (float)mean;
            scale[p] = p == 0 ? anchor_scale[r] : (float)sd;

            double folded[TS_PS], bmean = 0, bm2 = 0;

            for (int j = 0; j < TS_PS; j++) {
                double med = q[((size_t)p * TS_PS + j) * TS_Q + TS_MEDIAN];
                double normalized = (med - (double)anchor_loc[r]) / (double)anchor_scale[r];
                double centered = normalized * sd + mean - offset;
                folded[j] = fmin(fmax(centered, -clip), clip) + offset;
                bmean += folded[j];
            }

            bmean /= TS_PS;

            for (int j = 0; j < TS_PS; j++) {
                double delta = folded[j] - bmean;
                bm2 += delta * delta;
            }

            double total = count + TS_PS, delta = bmean - mean;
            mean += delta * TS_PS / total;
            m2 += bm2 + delta * delta * count * TS_PS / total;
            count = total;
        }

        for (int p = 0; p < patches; p++) {
            for (int j = 0; j < TS_PS; j++) {
                float *step = q + ((size_t)p * TS_PS + j) * TS_Q;
                for (int k = 0; k < TS_Q; k++) {
                    float normalized = (step[k] - anchor_loc[r]) / anchor_scale[r];
                    step[k] = normalized * scale[p] + loc[p];
                }
                ts_clamp_nonfinite(step);
            }
        }
    }
}
