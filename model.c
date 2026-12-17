#include "internal.h"
#include <yyjson.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double levels[TS_Q] = {.01, .05, .1,  .15, .2,  .25, .3,  .35, .4,  .45, .5,
                                    .55, .6,  .65, .7,  .75, .8,  .85, .9,  .95, .99};

const ts_architecture ts_architectures[4] = {{192, 3, 512, 8, "Timestral-5M"},
                                             {384, 6, 1024, 12, "Timestral-28M"},
                                             {640, 10, 1712, 20, "Timestral-123M"},
                                             {768, 12, 2048, 24, "Timestral-209M"}};

const char *timestral_model_name(const timestral_model *model) {
    return model ? model->architecture->name : NULL;
}

const double *timestral_quantile_levels(void) { return levels; }

timestral_options timestral_default_options(void) {
    return (timestral_options){32768, 32, 1, 1, 1e4f, 1e30f};
}

void timestral_free(timestral_model *m) {
    if (m) {
        ts_safetensors_close(m->file);
        free(m);
    }
}

static const ts_architecture *config_architecture(const char *path, char *err, size_t errlen) {
    yyjson_read_err read_error;
    yyjson_doc *doc = yyjson_read_file(path, 0, NULL, &read_error);
    if (!doc) {
        if (err && errlen) {
            if (read_error.code == YYJSON_READ_ERROR_FILE_OPEN) {
                snprintf(err, errlen, "cannot open %s: %s", path, strerror(errno));
            } else if (read_error.code == YYJSON_READ_ERROR_FILE_READ ||
                       read_error.code == YYJSON_READ_ERROR_MEMORY_ALLOCATION) {
                snprintf(err, errlen, "%s: %s", path, read_error.msg);
            } else {
                snprintf(err, errlen, "%s: %s at byte %zu", path, read_error.msg, read_error.pos);
            }
        }
        return NULL;
    }

    yyjson_val *root = yyjson_doc_get_root(doc);
    int ok = yyjson_is_obj(root) && yyjson_obj_size(root) == 22;
    const struct {
        const char *key;
        double value;
    } numbers[] = {{"patch_size", 32},      {"block_size", 32},          {"context_length", 32768},
                   {"rope_theta", 10000},   {"rope_partial_factor", .5}, {"norm_eps", 1e-6},
                   {"minimum_scale", 1e-6}, {"quantile_width_factor", 3}};
    for (size_t i = 0; i < sizeof(numbers) / sizeof(*numbers); i++) {
        yyjson_val *v = yyjson_obj_get(root, numbers[i].key);
        ok &= yyjson_is_num(v) && yyjson_get_num(v) == numbers[i].value;
    }

    const struct {
        const char *key;
        int value;
    } booleans[] = {{"attn_bias", 0},
                    {"mlp_bias", 0},
                    {"use_asinh", 1},
                    {"stabilize_with_global", 0},
                    {"covariate_enabled", 1},
                    {"split_context_horizon_attn", 1},
                    {"attend_missing_patches", 1}};
    for (size_t i = 0; i < sizeof(booleans) / sizeof(*booleans); i++) {
        yyjson_val *v = yyjson_obj_get(root, booleans[i].key);
        ok &= yyjson_is_bool(v) && yyjson_get_bool(v) == booleans[i].value;
    }

    ok &= yyjson_equals_str(yyjson_obj_get(root, "time_attn_gate"), "sdpa_sigmoid");
    ok &= yyjson_equals_str(yyjson_obj_get(root, "variate_attn_gate"), "sdpa_sigmoid");

    yyjson_val *schedule = yyjson_obj_get(root, "block_schedule");
    const ts_architecture *architecture = NULL;
    for (size_t i = 0; i < sizeof(ts_architectures) / sizeof(*ts_architectures); i++) {
        const ts_architecture *a = &ts_architectures[i];
        yyjson_val *width = yyjson_obj_get(root, "d_model");
        yyjson_val *heads = yyjson_obj_get(root, "num_heads");
        yyjson_val *ff = yyjson_obj_get(root, "mlp_hidden_dim");
        if (yyjson_is_int(width) && yyjson_get_int(width) == a->width && yyjson_is_int(heads) &&
            yyjson_get_int(heads) == a->heads && yyjson_is_int(ff) && yyjson_get_int(ff) == a->ff &&
            yyjson_is_arr(schedule) && yyjson_arr_size(schedule) == (size_t)a->layers) {
            architecture = a;
        }
    }
    ok &= architecture != NULL;
    for (int l = 0; architecture && l < architecture->layers; l++) {
        ok &= yyjson_equals_str(yyjson_arr_get(schedule, (size_t)l),
                                l % 4 == 3 ? "time_variate" : "time");
    }

    yyjson_val *knots = yyjson_obj_get(root, "quantile_knots");
    ok &= yyjson_is_arr(knots) && yyjson_arr_size(knots) == TS_Q;
    for (int i = 0; i < TS_Q; i++) {
        yyjson_val *v = yyjson_arr_get(knots, (size_t)i);
        ok &= yyjson_is_num(v) && yyjson_get_num(v) == levels[i];
    }

    yyjson_doc_free(doc);
    if (!ok && err && errlen) {
        snprintf(err, errlen, "unsupported Timestral configuration: %s", path);
    }
    return ok ? architecture : NULL;
}

static const float *
weight(timestral_model *m, const char *name, int rows, int cols, char *err, size_t errlen) {
    const ts_tensor *t = ts_safetensors_find(m->file, name);
    int rank = cols ? 2 : 1;
    if (!t || t->ndim != rank || t->shape[0] != rows || (cols && t->shape[1] != cols)) {
        if (err && errlen) {
            snprintf(err, errlen, "missing or invalid tensor: %s", name);
        }
        return NULL;
    }

    const float *p = ts_safetensors_data(m->file, t);
    for (size_t i = 0; i < t->bytes / sizeof(float); i++) {
        if (!isfinite(p[i])) {
            if (err && errlen) {
                snprintf(err, errlen, "non-finite weight: %s", name);
            }
            return NULL;
        }
    }
    return p;
}

static int residual_weights(timestral_model *m,
                            ts_resblock *r,
                            const char *prefix,
                            int in,
                            int out,
                            int bias,
                            char *err,
                            size_t errlen) {
    char name[256];
#define LOAD(field, suffix, nr, nc)                            \
    do {                                                       \
        snprintf(name, sizeof(name), "%s.%s", prefix, suffix); \
        r->field = weight(m, name, nr, nc, err, errlen);       \
        if (!r->field)                                         \
            return 0;                                          \
    } while (0)
    int hidden = 4 * m->architecture->width;
    LOAD(hidden, "hidden_layer.weight", hidden, in);
    LOAD(output, "output_layer.weight", out, hidden);
    LOAD(residual, "residual_layer.weight", out, in);

    if (bias) {
        LOAD(hidden_bias, "hidden_layer.bias", hidden, 0);
        LOAD(output_bias, "output_layer.bias", out, 0);
        LOAD(residual_bias, "residual_layer.bias", out, 0);
    }
#undef LOAD
    return 1;
}

timestral_model *timestral_load(const char *dir, char *err, size_t errlen) {
    if (err && errlen) {
        err[0] = 0;
    }
    if (!dir) {
        if (err && errlen) {
            snprintf(err, errlen, "model directory is NULL");
        }
        return NULL;
    }

    const uint32_t endian = 1;
    if (*(const unsigned char *)&endian != 1 || sizeof(float) != 4 || FLT_RADIX != 2 ||
        FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128) {
        if (err && errlen) {
            snprintf(err, errlen, "requires little-endian IEEE float32");
        }
        return NULL;
    }

    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/config.json", dir);
    if (n < 0 || (size_t)n >= sizeof(path)) {
        if (err && errlen) {
            snprintf(err, errlen, "model configuration path is too long");
        }
        return NULL;
    }

    const ts_architecture *architecture = config_architecture(path, err, errlen);
    if (!architecture) {
        return NULL;
    }

    timestral_model *m = calloc(1, sizeof(*m));
    if (!m) {
        if (err && errlen) {
            snprintf(err, errlen, "out of memory loading model");
        }
        return NULL;
    }
    m->architecture = architecture;
    int width = architecture->width, ff = architecture->ff;

    n = snprintf(path, sizeof(path), "%s/model.safetensors", dir);
    if (n < 0 || (size_t)n >= sizeof(path)) {
        if (err && errlen) {
            snprintf(err, errlen, "model weights path is too long");
        }
        goto fail;
    }

    m->file = ts_safetensors_open(path, err, errlen);
    if (!m->file) {
        goto fail;
    }

    int tensors = 11 + 7 * architecture->layers + 4 * (architecture->layers / 4);
    if (m->file->count != tensors) {
        if (err && errlen) {
            snprintf(err, errlen, "expected %d Timestral tensors", tensors);
        }
        goto fail;
    }

    if (!residual_weights(m, &m->embedding, "representation.patch_proj", 64, width, 1, err, errlen) ||
        !residual_weights(m, &m->head, "head.projection", width, TS_HEAD_OUT, 0, err, errlen)) {
        goto fail;
    }
    m->query = weight(m, "representation.forecast_query", width, 0, err, errlen);
    m->out_norm = weight(m, "transformer.out_norm.scale", width, 0, err, errlen);
    if (!m->query || !m->out_norm) {
        goto fail;
    }

    for (int l = 0; l < architecture->layers; l++) {
        ts_layer *layer = &m->layers[l];
        layer->n_attention = l % 4 == 3 ? 2 : 1;
        for (int a = 0; a < layer->n_attention; a++) {
            ts_attn_weights *w = &layer->attention[a];
            char name[256];
#define ATTN(field, suffix, nr, nc)                                          \
    do {                                                                     \
        snprintf(name, sizeof(name), "transformer.layers.%d.%s", l, suffix); \
        w->field = weight(m, name, nr, nc, err, errlen);                     \
        if (!w->field)                                                       \
            goto fail;                                                       \
    } while (0)
            snprintf(name, sizeof(name), "transformer.layers.%d.attn_norms.%d.scale", l, a);
            w->norm = weight(m, name, width, 0, err, errlen);
            if (!w->norm) {
                goto fail;
            }

            /* Attention index is not fixed across the time/variate schedule. */
            char suffix[96];
            snprintf(suffix, sizeof(suffix), "attns.%d.wQKV.weight", a);
            ATTN(qkv, suffix, 3 * width, width);
            snprintf(suffix, sizeof(suffix), "attns.%d.wO.weight", a);
            ATTN(output, suffix, width, width);
            snprintf(suffix, sizeof(suffix), "attns.%d._gate.weight", a);
            ATTN(gate, suffix, width, width);
#undef ATTN
        }

        char name[256];
#define LAYER(field, suffix, nr, nc)                                         \
    do {                                                                     \
        snprintf(name, sizeof(name), "transformer.layers.%d.%s", l, suffix); \
        layer->field = weight(m, name, nr, nc, err, errlen);                 \
        if (!layer->field)                                                   \
            goto fail;                                                       \
    } while (0)
        LAYER(norm, "mlp_norm.scale", width, 0);
        LAYER(w12, "mlp.w12.weight", 2 * ff, width);
        LAYER(w3, "mlp.w3.weight", width, ff);
#undef LAYER
    }

    return m;

fail:
    timestral_free(m);
    return NULL;
}
